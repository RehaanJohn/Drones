"""Bounded camera, decoding and output workers; HighGUI stays on the main thread."""
from collections import deque
import datetime
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

SHM_SLOTS = 6
DYNAMIC_KEYS = ('actual_size', 'measured_fps', 'read_and_decompress_ms', 'capture_count',
                'capture_cpu_percent', 'last_exposure_change_monotonic', 'acquisition_ms',
                'jpeg_decode_ms', 'shared_memory_write_ms', 'read_started_monotonic',
                'timestamp_kind', 'capture_failures', 'jpeg_decode_failures',
                'jpeg_frame_bytes', 'gray_conversion_ms')


def replace_latest(channel, value):
    try:
        channel.put_nowait(value)
    except queue.Full:
        try:
            channel.get_nowait()
        except queue.Empty:
            pass
        try:
            channel.put_nowait(value)
        except queue.Full:
            pass


class FrameHistory:
    def __init__(self, seconds=.5, byte_limit=64 * 1024 * 1024):
        self.seconds, self.byte_limit = seconds, byte_limit
        self.frames, self.bytes = deque(), 0
        self.sequence = 0

    def add(self, frame, captured_at, timestamp=None):
        timestamp = time.monotonic() if timestamp is None else timestamp
        self.sequence += 1
        item = (self.sequence, timestamp, captured_at, frame)
        self.frames.append(item)
        self.bytes += frame.nbytes
        while self.frames and (self.bytes > self.byte_limit or timestamp - self.frames[0][1] > self.seconds):
            self.bytes -= self.frames.popleft()[3].nbytes
        return item

    def snapshot(self):
        return tuple(self.frames)


def _attach_shm(name):
    from multiprocessing import shared_memory
    try:
        return shared_memory.SharedMemory(name=name, track=False)   # Python 3.13+: parent owns cleanup
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def _gray_payload(payload, mode):
    if payload.dtype != np.uint8 or not payload.size:
        return None
    width, height = mode['width'], mode['height']
    if mode['fourcc'] == 'MJPG':
        if payload.ndim != 2 or payload.shape[0] != 1:
            return None
        return cv2.imdecode(payload.reshape(-1), cv2.IMREAD_GRAYSCALE)
    if mode['fourcc'] == 'YUYV' and payload.size == width*height*2:
        # YUYV stores the native luma in every even byte.
        return np.ascontiguousarray(payload.reshape(height, width, 2)[:, :, 0])
    return None


def _enable_gray_capture(cap, mode):
    """Probe direct JPEG decoding or packed YUYV luma without color conversion."""
    if mode['fourcc'] not in ('MJPG', 'YUYV'):
        return False
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    for _ in range(3):
        ok, probe = cap.read()
        if ok and probe is not None:
            gray = _gray_payload(probe, mode)
            if gray is not None and gray.shape == (mode['height'], mode['width']):
                return True
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
    return False


def _forward_camera_errors(source, destination):
    padding = re.compile(rb'Corrupt JPEG data: [0-9]+ extraneous bytes before marker 0xd9')
    with source, destination:
        for line in source:
            if not padding.fullmatch(line.rstrip(b'\r\n')):
                destination.write(line)
                destination.flush()


def _linux_capture(options, channel, commands, slot_locks, slot_versions, stop=None):
    # libjpeg writes to native fd 2, bypassing Python's stderr. Filter only
    # in this dedicated camera child, including the initial probe frame.
    read_fd, write_fd = os.pipe()
    original = os.dup(2)
    forwarder = threading.Thread(target=_forward_camera_errors, daemon=True,
                                args=(os.fdopen(read_fd, 'rb'), os.fdopen(os.dup(original), 'wb')))
    forwarder.start()
    try:
        os.dup2(write_fd, 2)
        os.close(write_fd)
        _capture_frames(options, channel, commands, slot_locks, slot_versions, stop)
    finally:
        os.dup2(original, 2)
        os.close(original)
        forwarder.join(timeout=1)


def _capture_frames(options, channel, commands, slot_locks, slot_versions, stop):
    # Imported only inside the spawned child; the parent can terminate any stalled native call.
    if __package__:
        from . import linux_camera
    else:
        import linux_camera
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)
    cap = shm = None
    try:
        device = options.get('device')
        if device is None and options.get('camera') is not None:
            device = '/dev/video' + str(options['camera'])
        candidates = [linux_camera.inspect(device)] if device else linux_camera.list_devices()
        if not candidates:
            raise RuntimeError('No RGB capture modes found. Install v4l-utils and run --list-cameras.')
        # The parent probes one candidate per child, so a hung first device cannot hide a working second one.
        profile = candidates[0]
        cap = cv2.VideoCapture(profile['device'], cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError('Could not open ' + profile['device'])
        profile = linux_camera.configure(cap, profile, options)
        mode = profile['selected_mode']
        expected_size = mode['width'], mode['height']
        profile['runtime'] = runtime_inventory()
        gray_mode = bool(options.get('gray_capture')) and _enable_gray_capture(cap, mode)
        jpeg_mode = gray_mode and mode['fourcc'] == 'MJPG'
        if options.get('gray_capture'):
            print(f'Grayscale {mode["fourcc"]} capture ' + ('enabled' if gray_mode else 'unavailable; using color capture'),
                  file=sys.stderr, flush=True)
        if options.get('shm_name'):
            try:
                shm = _attach_shm(options['shm_name'])
            except Exception:
                shm = None   # fall back to sending frames through the queue
        slots, slot_bytes = options.get('shm_slots', SHM_SLOTS), options.get('shm_slot_bytes', 0)
        started, count, failures = time.monotonic(), 0, 0
        total_failures = jpeg_failures = 0
        sample_saved = False
        cpu_started = time.process_time()
        next_control = next_profile = 0
        while stop is None or not stop.is_set():
            begin = time.monotonic()
            ok, frame = cap.read()
            acquired = time.monotonic()
            raw = frame
            if ok and gray_mode and frame is not None:
                frame = _gray_payload(frame, mode)
                if jpeg_mode and (frame is None or not frame.size):
                    jpeg_failures += 1
            end = time.monotonic()
            if not ok or frame is None or not frame.size:
                failures += 1
                total_failures += 1
                if failures >= 10:
                    raise RuntimeError('USB camera stopped delivering frames')
                time.sleep(.05)
                continue
            failures = 0
            height, width = frame.shape[:2]
            if (width, height) != expected_size:
                raise RuntimeError(f'Camera delivered {width}x{height}, selected {mode["width"]}x{mode["height"]}; '
                                   'select an advertised mode explicitly')
            count += 1
            if (jpeg_mode and options.get('camera_test') and options.get('save_frames')
                    and not sample_saved and end-started >= min(2., options.get('test_seconds', 30))):
                directory = Path(options['save_frames'])
                directory.mkdir(parents=True, exist_ok=True)
                (directory / 'camera_payload.jpg').write_bytes(raw.tobytes())
                if not cv2.imwrite(str(directory / 'camera_payload_decoded.png'), frame):
                    raise RuntimeError('Could not save paired JPEG diagnostic image')
                sample_saved = True
                print(f'Saved original MJPEG payload and paired decoded image to {directory}',
                      file=sys.stderr, flush=True)
            profile['actual_size'] = [width, height]
            profile['measured_fps'] = count / max(.001, end - started)
            profile['read_and_decompress_ms'] = round((end - begin) * 1000, 2)
            profile['acquisition_ms'] = round((acquired - begin) * 1000, 2) if gray_mode else None
            profile['jpeg_decode_ms'] = round((end - acquired) * 1000, 2) if jpeg_mode else None
            profile['gray_conversion_ms'] = round((end - acquired) * 1000, 2) if gray_mode and not jpeg_mode else None
            profile['capture_failures'] = total_failures
            profile['jpeg_decode_failures'] = jpeg_failures if jpeg_mode else None
            profile['jpeg_frame_bytes'] = raw.nbytes if jpeg_mode else None
            profile['read_started_monotonic'] = begin
            profile['timestamp_kind'] = 'read_complete_after_decompression'
            profile['gray_capture_active'] = gray_mode
            profile['capture_count'] = count
            profile['capture_cpu_percent'] = 100 * (time.process_time() - cpu_started) / max(.001, end - started)
            if options.get('adaptive_exposure') and end >= next_control:
                try:
                    metric_time, metrics = commands.get_nowait()
                except queue.Empty:
                    pass
                else:
                    applied = profile['applied_controls'].get('exposure_absolute', {})
                    if end - metric_time < .5 and applied.get('validated'):
                        controls = profile['controls']
                        mean = metrics['mean'] if isinstance(metrics, dict) else metrics
                        value = linux_camera.exposure_step(controls['exposure_absolute'], applied['actual'], mean,
                                                           options.get('max_exposure_us', 2000),
                                                           metrics if isinstance(metrics, dict) else None)
                        if value != applied['actual']:
                            profile['applied_controls']['exposure_absolute'] = linux_camera.set_control(
                                profile['device'], 'exposure_absolute', value, controls)
                            profile['last_exposure_change_monotonic'] = end
                            next_control, next_profile = end + .5, 0
            # The full profile (mode tables, raw v4l2 text) is large: send it rarely, not per frame.
            full = None
            if end >= next_profile:
                full, next_profile = profile, end + 2
            dynamic = {key: profile[key] for key in DYNAMIC_KEYS if key in profile}
            captured = datetime.datetime.now().astimezone()
            if shm is not None and frame.nbytes <= slot_bytes:
                slot = count % slots
                copy_started = time.monotonic()
                with slot_locks[slot]:
                    np.ndarray(frame.shape, np.uint8, buffer=shm.buf, offset=slot * slot_bytes)[...] = frame
                    slot_versions[slot] = count
                profile['shared_memory_write_ms'] = (time.monotonic() - copy_started) * 1000
                dynamic['shared_memory_write_ms'] = profile['shared_memory_write_ms']
                replace_latest(channel, ('shm', (slot, frame.shape, count), end, captured, full, dynamic))
            else:
                replace_latest(channel, ('frame', frame, end, captured, full, dynamic))
    except Exception as exc:
        # Errors must survive queue pressure. The parent continues consuming while this bounded put waits.
        try:
            channel.put(('error', str(exc)), timeout=1)
        except queue.Full:
            pass
    finally:
        if cap is not None:
            cap.release()
        if shm is not None:
            try:
                shm.close()
            except BufferError:
                pass


class ProcessCapture:
    """Linux driver ownership in a killable process, with at most three restarts.

    Frames travel through shared memory; only a small message crosses the queue, which avoids
    pickling ~6 MB per frame on a Pi.
    """
    def __init__(self, options, timeout=5, retries=3):
        self.options = dict(options)
        self.timeout, self.retries = timeout, retries
        self.process = self.channel = None
        self.commands = None
        self.shm = None
        self.slot_bytes = 0
        self.profile = None
        self.restart_count = 0
        self.captured_monotonic = 0
        self.context = mp.get_context('spawn')
        self.slot_locks = self.slot_versions = None
        self.candidates = []
        self.stop = None

    def _start(self):
        self.received_since_restart = 0
        options = dict(self.options)
        self.slot_bytes = options['width'] * options['height'] * 3
        try:
            from multiprocessing import shared_memory
            self.shm = shared_memory.SharedMemory(create=True, size=SHM_SLOTS * self.slot_bytes)
            options.update(shm_name=self.shm.name, shm_slots=SHM_SLOTS, shm_slot_bytes=self.slot_bytes)
        except (OSError, ValueError, ImportError):
            self.shm = None
            options['shm_name'] = None
        self.channel = self.context.Queue(maxsize=2)
        self.commands = self.context.Queue(maxsize=1)
        self.stop = self.context.Event()
        self.slot_locks = [self.context.Lock() for _ in range(SHM_SLOTS)]
        self.slot_versions = self.context.Array('Q', SHM_SLOTS, lock=False)
        self.process = self.context.Process(target=_linux_capture,
                                            args=(options, self.channel, self.commands,
                                                  self.slot_locks, self.slot_versions, self.stop), daemon=True)
        self.process.start()

    def _close(self):
        if self.process is not None:
            if self.stop is not None:
                self.stop.set()
                self.process.join(.5)
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(1)
            self.process.close()
        if self.channel is not None:
            self.channel.cancel_join_thread()
            self.channel.close()
        if self.commands is not None:
            self.commands.cancel_join_thread()
            self.commands.close()
        if self.shm is not None:
            try:
                self.shm.close()
            except BufferError:
                pass
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
            self.shm = None
        self.process = self.channel = None
        self.commands = None
        self.slot_locks = self.slot_versions = None

    def _copy_shared_frame(self, payload):
        slot, shape, generation = payload
        lock = self.slot_locks[slot]
        if not lock.acquire(timeout=.5):
            raise RuntimeError('Camera shared-memory slot is stalled')
        try:
            if self.slot_versions[slot] != generation:
                return None  # The message refers to a slot that has since been reused.
            return np.ndarray(shape, np.uint8, buffer=self.shm.buf,
                              offset=slot * self.slot_bytes).copy()
        finally:
            lock.release()

    def meter(self, observation):
        if self.commands is not None:
            replace_latest(self.commands, (observation['capture_monotonic'], observation['quality']))

    def __enter__(self):
        if not self.options.get('device') and self.options.get('camera') is None:
            if __package__:
                from .linux_camera import list_devices
            else:
                from linux_camera import list_devices
            self.candidates = [p['device'] for p in list_devices()]
            if not self.candidates:
                raise RuntimeError('No RGB USB webcam found; run --list-cameras')
            self.options['device'] = self.candidates.pop(0)
        self._start()
        return self

    def read(self, timeout=None):
        while True:
            try:
                message = self.channel.get(timeout=self.timeout if timeout is None else timeout)
                # Drain notifications, retaining any full profile and never swallowing errors.
                while message[0] != 'error':
                    if message[4] is not None:
                        self.profile = message[4]
                    try:
                        newer = self.channel.get_nowait()
                    except queue.Empty:
                        break
                    message = newer
                if message[0] == 'error':
                    raise RuntimeError(message[1])
                kind, payload, stamp, captured, full, dynamic = message
                copy_started = time.monotonic()
                if kind == 'shm':
                    frame = self._copy_shared_frame(payload)
                    if frame is None:
                        continue
                else:
                    frame = payload
                if full is not None:
                    self.profile = full
                if self.profile is not None:
                    self.profile.update(dynamic)
                    self.profile['shared_memory_read_ms'] = (time.monotonic() - copy_started) * 1000
                    self.profile['queue_residence_ms'] = (copy_started - stamp) * 1000
                    self.received_since_restart += 1
                    self.profile['capture_queue_drops'] = max(0, self.profile.get('capture_count', 0) - self.received_since_restart)
                self.captured_monotonic = stamp
                self.candidates.clear()  # Once selected, reconnect only to this camera identity.
                return frame, (time.monotonic() - stamp) * 1000, captured
            except (queue.Empty, RuntimeError) as exc:
                self._close()
                if self.candidates:
                    failed = self.options['device']
                    self.options['device'] = self.candidates.pop(0)
                    print(f'Camera {failed} unavailable ({exc or "frame timeout"}). '
                          f'Trying {self.options["device"]}.', file=sys.stderr, flush=True)
                    self._start()
                    continue
                if self.restart_count >= self.retries:
                    raise RuntimeError(f'Camera unavailable after {self.retries} restarts: {exc or "frame timeout"}') from exc
                self.restart_count += 1
                print(f'Camera retry {self.restart_count}/{self.retries}: {exc or "frame timeout"}', file=sys.stderr, flush=True)
                self._start()

    def __exit__(self, *exc):
        self._close()


class DecoderWorker:
    def __init__(self, detector, interval=.1, diagnostics=False):
        self.detector, self.interval = detector, interval
        self.diagnostics = diagnostics
        self.input, self.results = queue.Queue(1), queue.Queue(2)
        self.stop = threading.Event()
        self.error = None
        self.observations = []
        self.stats = {}
        self.dropped_results = 0
        self.confirmed = queue.Queue(128)
        self.thread = threading.Thread(target=self._run, name='qr-decode', daemon=True)
        self.seen = deque(maxlen=128)
        self.settings = queue.Queue(1)
        self.minimum_stamp = None
        self.result_sink = None

    def set_lighting(self, enabled, since=None):
        replace_latest(self.settings, (bool(enabled), since))

    def __enter__(self):
        self.thread.start()
        return self

    def submit(self, history):
        replace_latest(self.input, history)

    def _score(self, image):
        """Cheap sharpness of tracked ROIs (or a downsampled frame) to pick the best skipped frame."""
        tracker = self.detector.tracker
        regions = [tracker.crop(image, t.corners) for t in tracker.tracks]
        regions = [r for r in regions if r is not None and r.size]
        if not regions:
            regions = [image[::4, ::4]]
        scores = []
        for region in regions:
            step = max(1, int(np.ceil(max(region.shape[:2]) / 160)))
            region = region[::step, ::step]
            gray = region if region.ndim == 2 else cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            low, high = np.percentile(gray, (5, 95))
            scores.append(float(np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var()) * (high - low)))
        return max(scores)

    def _run(self):
        try:
            while not self.stop.is_set():
                try:
                    history = self.input.get(timeout=.1)
                except queue.Empty:
                    continue
                if not history:
                    continue
                try:
                    lighting, self.minimum_stamp = self.settings.get_nowait()
                except queue.Empty:
                    pass
                else:
                    self.detector.lighting = lighting
                    self.detector.reset()
                    self.seen.clear()
                if self.minimum_stamp is not None:
                    history = tuple(item for item in history if item[1] >= self.minimum_stamp)
                unseen = [item for item in history if item[0] not in self.seen]
                if not unseen:
                    continue
                started = time.monotonic()
                latest = unseen[-1]
                chosen = latest
                # When decoding is slower than capture, frames get skipped: of the newest few,
                # decode the sharpest instead of blindly the last (latest wins ties).
                if len(unseen) > 1 and self.detector.tracker.tracks:
                    chosen = max(reversed(unseen[-3:]), key=lambda item: self._score(item[3]))
                for item in unseen:
                    self.seen.append(item[0])
                sequence, stamp, captured, frame = chosen
                observations = list(self.detector.observe(frame, sequence, stamp, captured))
                completed = time.monotonic()
                processed = {'frame_id': sequence, 'capture_monotonic': stamp,
                             'latency_ms': (completed - stamp) * 1000, 'result_monotonic': completed,
                             'decode_ms': self.detector.last_stats.get('decode_ms', 0)}
                if self.diagnostics:
                    if __package__:
                        from .tracking import quality
                    else:
                        from tracking import quality
                    step = max(1, int(np.ceil(max(frame.shape[:2]) / 320)))
                    processed['image_quality'] = quality(frame[::step, ::step])
                self.observations = observations
                for observation in observations:
                    if observation['confirmed'] and observation['payload']:
                        observation.update(result_monotonic=completed,
                                           decode_ms=self.detector.last_stats.get('decode_ms', 0))
                        try:
                            self.confirmed.put_nowait(observation)
                        except queue.Full as exc:
                            raise RuntimeError('Confirmed result queue full; output must catch up') from exc
                self.stats = dict(self.detector.last_stats, worker_ms=(completed - started) * 1000,
                                  frame_age_ms=(completed - stamp) * 1000,
                                  processed_frames=[processed], completed_monotonic=completed)
                self.stats['worker_budget_overrun_ms'] = max(0, self.stats['worker_ms'] - self.detector.tracker.budget * 1000)
                # Bound output and make drops observable, without stalling capture or preview.
                try:
                    self.results.put_nowait((observations, self.stats))
                except queue.Full:
                    self.dropped_results += 1
                self.stop.wait(max(0, self.interval - (time.monotonic() - started)))
        except Exception as exc:
            self.error = exc

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(2)
        if self.result_sink:
            while True:
                try:
                    self.result_sink([self.confirmed.get_nowait()])
                except queue.Empty:
                    break
        if self.thread.is_alive():
            print('Decoder is finishing a native call; pending results will be discarded.', file=sys.stderr)


class OutputWorker:
    def __init__(self, writer, save_frames=None, observations=False):
        self.writer, self.save_frames, self.log_observations = writer, save_frames, observations
        self.queue = queue.Queue(16)
        self.confirmed = queue.Queue(128)
        self.stop = threading.Event()
        self.error = None
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name='qr-output')

    def __enter__(self):
        self.thread.start()
        return self

    def submit(self, observations, frame=None, deliver_confirmed=True):
        for observation in observations if deliver_confirmed else ():
            if observation['confirmed'] and observation['payload']:
                try:
                    self.confirmed.put_nowait(observation)
                except queue.Full as exc:
                    raise RuntimeError('Confirmed output queue full; result not silently discarded') from exc
        try:
            self.queue.put_nowait((observations, frame))
        except queue.Full:
            self.dropped += 1
            print('Output queue full; result batch dropped', file=sys.stderr, flush=True)

    def _run(self):
        try:
            while not self.stop.is_set() or not self.queue.empty() or not self.confirmed.empty():
                while True:
                    try:
                        observation = self.confirmed.get_nowait()
                    except queue.Empty:
                        break
                    self.writer.record(observation['payload'], observation['captured_at'], observation)
                try:
                    observations, saved = self.queue.get(timeout=.1)
                except queue.Empty:
                    self.writer.poll_links()
                    continue
                for observation in observations:
                    if self.log_observations:
                        record = dict(observation, type='observation')
                        if record['captured_at'] is not None:
                            record['captured_at'] = record['captured_at'].isoformat()
                        self.writer._write(record)
                self.writer.poll_links()
                if saved is not None and self.save_frames:
                    stamp, image = saved
                    path = Path(self.save_frames) / (stamp.strftime('%Y%m%d_%H%M%S_%f') + '.png')
                    if not cv2.imwrite(str(path), image):
                        raise OSError(f'Could not save {path}')
                    print(f'[snapshot] saved={path.resolve()}', file=sys.stderr, flush=True)
            self.writer.cancel_pending()
        except Exception as exc:
            self.error = exc

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(3)
        if self.thread.is_alive():
            raise RuntimeError('Output worker did not finish within three seconds')
        if self.error:
            raise RuntimeError(f'Output worker failed: {self.error}') from self.error


def runtime_inventory():
    """Build facts, not assumptions about a wheel's JPEG/SIMD configuration."""
    import platform
    return dict(platform=platform.platform(), machine=platform.machine(),
                python=platform.python_version(), opencv=cv2.__version__,
                opencv_threads=cv2.getNumThreads(),
                codec_build=[line.strip() for line in cv2.getBuildInformation().splitlines()
                             if any(key in line for key in ('JPEG:', 'SIMD', 'NEON', 'Parallel framework'))])


def live_overlay(frame, analysis=None, max_width=None):
    """Current camera remains untouched by stale geometry; evidence gets its own inset."""
    if max_width is not None and frame.shape[1] > max_width:
        frame = cv2.resize(frame, (max_width, round(frame.shape[0]*max_width/frame.shape[1])),
                           interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    cv2.putText(image, 'LIVE CAMERA | Q / Esc to quit', (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 255), 1)
    if analysis is not None:
        source, observations, stamp = analysis
        h, w = image.shape[:2]
        tw, th = max(1, int(w * .4)), max(1, int(h * .4))
        if max_width is not None:
            scale = np.array([tw/source.shape[1], th/source.shape[0]])
            thumb = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA)
            scaled = [dict(o, corners=(np.asarray(o['corners'])*scale).tolist())
                      for o in observations if o['corners'] is not None]
            image[h-th:, w-tw:] = overlay(thumb, scaled)
        else:
            image[h-th:, w-tw:] = cv2.resize(overlay(source, observations), (tw, th),
                                              interpolation=cv2.INTER_AREA)
        cv2.putText(image, f'Last analysis: {(time.monotonic()-stamp)*1000:.0f} ms old',
                    (w-tw, max(45, h-th-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
    return image


def overlay(frame, observations):
    image = frame.copy()
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for observation in observations:
        if observation['corners'] is None:
            continue
        points = np.array(observation['corners'], np.int32)
        color = (0, 200, 0) if observation['confirmed'] else ((255, 200, 0) if observation['payload'] else (0, 180, 255))
        cv2.polylines(image, [points], True, color, 2)
        q = observation['quality']
        status = 'confirmed' if observation['confirmed'] else ('decoded' if observation['payload'] else 'candidate')
        label = f"#{observation['track_id']} {status} {observation['method']} px/module~{q['module_px_estimate']:.1f}"
        label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
        x = min(max(0, int(points[:, 0].min())), max(0, image.shape[1] - label_size[0] - 4))
        y = min(max(label_size[1] + 4, int(points[:, 1].min()) - 5), image.shape[0] - baseline - 1)
        cv2.rectangle(image, (x, y - label_size[1] - 3), (x + label_size[0] + 3, y + baseline), (20,20,20), -1)
        cv2.putText(image, label, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
    return image


def system_metrics():
    result = {}
    try:
        result['temperature_c'] = int(Path('/sys/class/thermal/thermal_zone0/temp').read_text()) / 1000
    except (OSError, ValueError):
        pass
    if sys.platform.startswith('linux'):
        try:
            result['throttled'] = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True,
                                                  text=True, timeout=1).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            import resource
            result['max_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except ImportError:
            pass
    return result
