import datetime
import io
import json
from pathlib import Path
import queue
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import linux_camera
import pipeline
import qualification
import scanner
import tracking


CONTROLS = '''
 auto_exposure 0x009a0901 (menu) : min=0 max=3 default=3 value=3
        1: Manual Mode
        3: Aperture Priority Mode
 exposure_time_absolute 0x009a0902 (int) : min=1 max=10000 step=1 default=156 value=100
 focus_absolute 0x009a090a (int) : min=0 max=255 step=5 default=0 value=20 flags=inactive
'''
FORMATS = '''
 [0]: 'MJPG' (Motion-JPEG)
    Size: Discrete 1920x1080
        Interval: Discrete 0.033s (30.000 fps)
 [1]: 'YUYV' (YUYV 4:2:2)
    Size: Discrete 1920x1080
        Interval: Discrete 0.200s (5.000 fps)
    Size: Discrete 640x480
        Interval: Discrete 0.033s (30.000 fps)
'''


def qr_frame(payload='https://qr-codes.io/zuabFE', x=100):
    code = cv2.QRCodeEncoder_create().encode(payload)
    code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    code = cv2.resize(code, (180, 180), interpolation=cv2.INTER_NEAREST)
    frame = np.full((400, 640, 3), 160, np.uint8)
    frame[100:280, x:x + 180] = cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)
    return frame


class LinuxCameraTests(unittest.TestCase):
    def test_realistic_modes_keep_resolution_and_format(self):
        profile = {'modes': linux_camera.parse_modes(FORMATS)}
        self.assertEqual(linux_camera.choose_mode(profile, 1920, 1080, 30)['fourcc'], 'MJPG')
        self.assertEqual(linux_camera.choose_mode(profile, 1920, 1080, 30, 'YUYV')['fps'], 5)
        with self.assertRaisesRegex(RuntimeError, 'silently'):
            linux_camera.choose_mode(profile, 1280, 720, 30)

    def test_auto_resolution_uses_the_largest_native_mode_within_limits(self):
        profile = {'modes': linux_camera.parse_modes(FORMATS)}
        mode = linux_camera.choose_mode(profile, 1280, 720, 30, auto_resolution=True)
        self.assertEqual((mode['width'], mode['height'], mode['fourcc']), (640, 480, 'YUYV'))
        exact = linux_camera.choose_mode(profile, 1920, 1080, 30, auto_resolution=True)
        self.assertEqual((exact['width'], exact['height']), (1920, 1080))

    def test_linux_control_aliases_units_and_readback(self):
        controls = linux_camera.parse_controls(CONTROLS)
        self.assertEqual(controls['exposure_auto']['menu'][1], 'Manual Mode')
        with patch.object(linux_camera, 'ctl', side_effect=['', CONTROLS]) as ctl:
            result = linux_camera.set_control('/dev/video2', 'exposure_absolute', 100, controls)
        self.assertTrue(result['validated'])
        self.assertIn('exposure_time_absolute=100', ctl.call_args_list[0].args[1])

    def test_unsupported_inactive_and_invalid_controls_never_written(self):
        controls = linux_camera.parse_controls(CONTROLS)
        with patch.object(linux_camera, 'ctl') as ctl:
            self.assertFalse(linux_camera.set_control('camera', 'gain', 1, controls)['supported'])
            self.assertFalse(linux_camera.set_control('camera', 'focus_absolute', 20, controls)['supported'])
            with self.assertRaises(RuntimeError):
                linux_camera.set_control('camera', 'exposure_absolute', 10001, controls)
        ctl.assert_not_called()

    def test_failed_manual_mode_does_not_set_exposure(self):
        profile = {'device': '/dev/video1', 'controls': linux_camera.parse_controls(CONTROLS),
                   'modes': linux_camera.parse_modes(FORMATS)}
        options = dict(width=1920, height=1080, fps=30, exposure_us=1000)
        with patch.object(linux_camera, 'set_control', return_value={'validated': False}) as setter:
            linux_camera.configure(Mock(get=Mock(return_value=30)), profile, options)
        self.assertEqual(setter.call_count, 1)

    def test_image_defaults_restore_changed_supported_controls_only(self):
        before = '''
 contrast 0x00980901 (int) : min=0 max=511 step=1 default=256 value=0
 gamma 0x00980910 (int) : min=10 max=30 step=10 default=20 value=10
 sharpness 0x0098091b (int) : min=0 max=256 step=1 default=128 value=0
 brightness 0x00980900 (int) : min=-127 max=127 step=1 default=0 value=0
'''
        after = before.replace('default=256 value=0', 'default=256 value=256').replace(
            'default=20 value=10', 'default=20 value=20').replace('default=128 value=0', 'default=128 value=128')
        profile = {'device': '/dev/video1', 'controls': linux_camera.parse_controls(before),
                   'modes': linux_camera.parse_modes(FORMATS)}
        options = dict(width=1920, height=1080, fps=30, image_defaults=True)
        with patch.object(linux_camera, 'ctl', side_effect=[before, after]), \
                patch.object(linux_camera, 'set_control', return_value={'validated': True}) as setter:
            linux_camera.configure(Mock(get=Mock(return_value=30)), profile, options)
        self.assertEqual([(call.args[1], call.args[2]) for call in setter.call_args_list],
                         [('contrast', 256), ('gamma', 20), ('sharpness', 128)])
        self.assertEqual(profile['controls']['contrast']['value'], 256)

    def test_exposure_feedback_deadband_ceiling_and_steps(self):
        control = {'min': 1, 'max': 10000, 'step': 1}
        self.assertEqual(linux_camera.exposure_step(control, 10, 120), 10)
        self.assertLess(linux_camera.exposure_step(control, 10, 220), 10)
        self.assertGreater(linux_camera.exposure_step(control, 10, 40), 10)
        self.assertEqual(linux_camera.exposure_step(control, 20, 40), 20)

    def test_camera_profiles_are_keyed_and_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = linux_camera.save_profile(directory, {'key': 'usb123', 'actual_size': [1920, 1080]})
            self.assertEqual(path.name, 'usb123.json')
            self.assertEqual(json.loads(path.read_text())['actual_size'], [1920, 1080])
            self.assertFalse(path.with_suffix('.tmp').exists())


class TrackingTests(unittest.TestCase):
    def test_overrunning_full_scan_does_not_starve_native_tiles(self):
        detector = Mock()
        def slow_decode(image):
            time.sleep(.015)
            return ([], [])
        detector.detectAndDecode.side_effect = slow_decode
        engine = scanner.QRScanner(detector, use_zxing=False, lighting=False,
                                   tiles_per_frame=1, budget_ms=1)
        frame = np.zeros((200, 400, 3), np.uint8)
        engine.observe(frame, 1, 10)
        self.assertEqual(engine.cursor, 0)
        self.assertGreater(engine.last_stats['budget_overrun_ms'], 0)
        engine.observe(frame, 2, 10.1)
        self.assertEqual(engine.cursor, 1)

    def test_successful_crop_does_not_build_unused_recovery_variants(self):
        engine = scanner.QRScanner(tiles_per_frame=0, budget_ms=300)
        engine.observe(qr_frame(), 1, 10)
        with patch.object(tracking, 'variants', side_effect=AssertionError('Unnecessary correction')):
            result = engine.observe(qr_frame(), 2, 10.1)
        self.assertTrue(any(o['confirmed'] for o in result))

    def test_duplicate_frame_cannot_confirm_but_second_capture_does(self):
        engine = scanner.QRScanner(tiles_per_frame=0, budget_ms=300, confirm_frames=2)
        frame = qr_frame()
        first = engine.observe(frame, 1, 10)
        self.assertTrue(any(o['payload'] for o in first))
        self.assertFalse(any(o['confirmed'] for o in first))
        duplicate = engine.observe(frame, 1, 10)
        self.assertFalse(any(o['confirmed'] for o in duplicate))
        second = engine.observe(frame, 2, 10.1)
        self.assertTrue(any(o['confirmed'] and o['payload'] == 'https://qr-codes.io/zuabFE' for o in second))

    def test_tracking_handles_translation_without_mutating_input(self):
        engine = scanner.QRScanner(tiles_per_frame=0, budget_ms=300)
        first, second = qr_frame(), qr_frame(x=110)
        saved = second.copy()
        engine.observe(first, 1, 10)
        result = engine.observe(second, 2, 10.1)
        self.assertTrue(any(o['confirmed'] for o in result))
        np.testing.assert_array_equal(second, saved)

    def test_expired_track_does_not_confirm_new_encounter(self):
        engine = scanner.QRScanner(tiles_per_frame=0, budget_ms=300, confirm_frames=2)
        engine.observe(qr_frame(), 1, 10)
        observations = engine.observe(qr_frame(), 2, 13)
        self.assertFalse(any(o['confirmed'] for o in observations))

    def test_historical_detection_does_not_rewind_geometry(self):
        engine = scanner.QRScanner(tiles_per_frame=0, budget_ms=300)
        engine.observe(qr_frame(), 2, 10.1)
        geometry = engine.tracker.tracks[0].corners.copy()
        engine.observe(qr_frame(x=95), 1, 10)
        np.testing.assert_array_equal(engine.tracker.tracks[0].corners, geometry)
        self.assertEqual(engine.tracker.tracks[0].seen, 10.1)

    def test_independent_candidates_are_tracked_without_decoding(self):
        detector = Mock()
        detector.detectAndDecode.return_value = ([], [])
        engine = scanner.QRScanner(detector, use_zxing=False, lighting=False, budget_ms=300)
        points = np.float32([[[10, 10], [40, 10], [40, 40], [10, 40]],
                            [[70, 70], [100, 70], [100, 100], [70, 100]]])
        engine.qr = Mock()
        engine.qr.detectAndDecode.return_value = ('', None, None)
        with patch.object(engine.tracker.finder, 'find', return_value=[(p, 100) for p in points]):
            result = engine.observe(np.zeros((128, 128, 3), np.uint8), 1, 10)
        self.assertEqual(len(engine.tracker.tracks), 2)
        self.assertEqual(len({o['track_id'] for o in result}), 2)

    def test_variants_bounded_and_rectification_rejects_degenerate_corners(self):
        image = qr_frame()
        self.assertLessEqual(len(tracking.variants(image, tracking.quality(image))), 2)
        self.assertIsNone(tracking.rectified(image, np.zeros((4, 2), np.float32)))


class WorkerTests(unittest.TestCase):
    def test_new_trial_excludes_pretrial_history(self):
        detector = Mock()
        detector.tracker = SimpleNamespace(budget=.1, tracks=[])
        detector.last_stats = {'decode_ms':0}
        detector.observe.return_value = []
        frame = np.zeros((100,100,3),np.uint8)
        now = time.monotonic()
        history = ((1,now-.1,None,frame), (2,now+.01,None,frame))
        with pipeline.DecoderWorker(detector,interval=0) as worker:
            worker.set_lighting(True,since=now)
            worker.submit(history)
            _, stats = worker.results.get(timeout=1)
        self.assertEqual([row['frame_id'] for row in stats['processed_frames']],[2])
        detector.reset.assert_called_once()

    def test_empty_overbudget_decode_does_not_retry_or_score_history(self):
        detector = Mock()
        detector.tracker = SimpleNamespace(budget=.01, tracks=[])
        detector.last_stats = {'decode_ms':30}
        def decode(*args):
            time.sleep(.03)
            return []
        detector.observe.side_effect = decode
        frame = np.zeros((100,100,3), np.uint8)
        history = ((1,time.monotonic()-.1,None,frame), (2,time.monotonic(),None,frame))
        with patch.object(pipeline.np, 'percentile', side_effect=AssertionError('Scored old frame outside budget')):
            with pipeline.DecoderWorker(detector, interval=0) as worker:
                worker.submit(history)
                observations, stats = worker.results.get(timeout=1)
        self.assertEqual(observations, [])
        detector.observe.assert_called_once()
        self.assertEqual(detector.observe.call_args.args[1], 2)
        self.assertEqual(len(stats['processed_frames']), 1)

    def test_decoder_worker_confirms_distinct_frames_and_stops(self):
        history = pipeline.FrameHistory()
        detector = scanner.QRScanner(tiles_per_frame=0, budget_ms=300, confirm_frames=2)
        stamp = datetime.datetime.now().astimezone()
        with pipeline.DecoderWorker(detector, interval=0) as worker:
            history.add(qr_frame(), stamp)
            worker.submit(history.snapshot())
            first, _ = worker.results.get(timeout=3)
            self.assertFalse(any(o['confirmed'] for o in first))
            history.add(qr_frame(x=105), stamp)
            worker.submit(history.snapshot())
            second, _ = worker.results.get(timeout=3)
            self.assertTrue(any(o['confirmed'] for o in second))
        self.assertIsNone(worker.error)
        self.assertFalse(worker.thread.is_alive())

    def test_history_enforces_age_and_byte_cap(self):
        history = pipeline.FrameHistory(byte_limit=200)
        image = np.zeros((10, 10), np.uint8)
        for index in range(3):
            history.add(image, None, index * .1)
        self.assertEqual(history.bytes, 200)
        self.assertEqual(len(history.snapshot()), 2)
        history.add(image, None, 1)
        self.assertEqual(len(history.snapshot()), 1)

    def test_queue_replaces_stale_work(self):
        channel = queue.Queue(1)
        pipeline.replace_latest(channel, 1)
        pipeline.replace_latest(channel, 2)
        self.assertEqual(channel.get_nowait(), 2)

    def test_process_camera_timeout_has_bounded_restarts(self):
        capture = pipeline.ProcessCapture({}, retries=2)
        channel = Mock()
        channel.get.side_effect = queue.Empty
        capture.channel = channel
        with patch.object(capture, '_close'), patch.object(capture, '_start'), patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError, 'after 2 restarts'):
                capture.read()
        self.assertEqual(capture.restart_count, 2)

    def test_camera_discovery_tries_candidates_before_using_restart_budget(self):
        capture = pipeline.ProcessCapture({'device': '/dev/video0'}, retries=0)
        capture.candidates = ['/dev/video2', '/dev/video4']
        image = np.zeros((12, 20), np.uint8)
        channel = Mock()
        channel.get.side_effect = [queue.Empty, queue.Empty, ('frame', image, 1., None, None, {})]
        channel.get_nowait.side_effect = queue.Empty
        capture.channel = channel
        with patch.object(capture, '_close'), patch.object(capture, '_start') as start:
            frame, _, _ = capture.read()
        self.assertIs(frame, image)
        self.assertEqual(start.call_count, 2)
        self.assertEqual(capture.options['device'], '/dev/video4')
        self.assertEqual(capture.restart_count, 0)

    def test_output_emits_only_confirmed_payloads_and_drains(self):
        stream = io.StringIO()
        stamp = datetime.datetime.now().astimezone()
        observations = [{'payload': 'provisional', 'confirmed': False, 'captured_at': stamp},
                        {'payload': 'confirmed', 'confirmed': True, 'captured_at': stamp}]
        with patch('builtins.print'), pipeline.OutputWorker(scanner.ScanWriter(stream)) as output:
            output.submit(observations)
        self.assertEqual(json.loads(stream.getvalue())['data'], 'confirmed')


class QualificationTests(unittest.TestCase):
    def test_flight_target_is_version_one_with_quiet_zone(self):
        target = qualification.mission_target('0 7')
        self.assertEqual(target.shape, (29, 29))
        self.assertTrue(np.all(target[:4] == 255))
        self.assertTrue(np.all(target[:, -4:] == 255))
        image = cv2.resize(target, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
        self.assertEqual(cv2.QRCodeDetector().detectAndDecode(image)[0], '07')

    def test_flight_optics_uses_slant_and_can_infer_fov(self):
        projected = qualification.optical_report(1920, 21, 280, 8, hfov=70,
                                                  altitude_m=8, tilt_deg=30)
        self.assertAlmostEqual(projected['distance_m'], 8/np.cos(np.deg2rad(30)))
        measured = qualification.optical_report(1920, 21, 280, 8,
            outer_pixels=projected['compressed_outer_pixels'], altitude_m=8, tilt_deg=30)
        self.assertAlmostEqual(measured['estimated_hfov_deg'], 70)

    @unittest.skipIf(scanner.zxingcpp is None, 'ZXing required for direct camera calibration')
    def test_camera_fov_calibration_uses_detected_symbol_width(self):
        target = qualification.mission_target('12')
        image = np.full((1080, 1920), 180, np.uint8)
        width = round(1920*.28/(2*2*np.tan(np.deg2rad(35))))
        image[450:450+width, 860:860+width] = cv2.resize(target, (width,width), interpolation=cv2.INTER_NEAREST)
        report = qualification.calibrate_frame(image, 280, 2)
        self.assertAlmostEqual(report['estimated_hfov_deg'], 70, delta=1)
        self.assertEqual(report['decoded_payload'], '12')

    def test_flight_gate_uses_altitude_and_hover(self):
        row = {'condition': 'sun', 'expected': ['12'], 'success': True, 'incorrect_payloads': [],
               'distance_m': 9.24, 'altitude_m': 8, 'stable_hover': True, 'obliquity_deg': 30}
        result = qualification.summarize([row]*100, flight=True)['sun']
        self.assertTrue(result['qualification_pass'])
        self.assertEqual(result['eligible_8m_hover_attempts'], 100)
        self.assertFalse(qualification.summarize([dict(row, stable_hover=False)]*100,
                                                  flight=True)['sun']['qualification_pass'])

    def test_optics_distinguishes_resolution_limit_from_decode_claim(self):
        report = qualification.optical_report(1920, 29, 297, 10, hfov=70)
        self.assertLess(report['native_pixels_per_module'], 1.2)
        self.assertFalse(report['sampling_gate_pass'])
        self.assertLess(report['four_pixel_distance_estimate_m'], 3)

    def test_qualification_confidence_requires_enough_trials(self):
        self.assertLess(qualification.binomial_lower(299, 300), .99)
        self.assertGreater(qualification.binomial_lower(300, 300), .99)
        row = {'condition': 'sun', 'expected': ['url'], 'success': True, 'incorrect_payloads': [],
               'distance_m': 10, 'stable_hover': True, 'obliquity_deg': 0}
        self.assertFalse(qualification.summarize([row])['sun']['qualification_pass'])
        self.assertTrue(qualification.summarize([row] * 300)['sun']['qualification_pass'])
        self.assertFalse(qualification.summarize([dict(row, distance_m=3)] * 300)['sun']['qualification_pass'])

    def test_video_replay_confirms_real_url_without_truth_in_decoder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (640, 400))
            if not writer.isOpened():
                self.skipTest('MJPEG video writer unavailable')
            for _ in range(20):
                writer.write(qr_frame())
            writer.release()
            trial = {'id': 'real-url', 'condition': 'sun', 'start_s': 0, 'end_s': 1.9,
                     'expected': ['https://qr-codes.io/zuabFE']}
            result = qualification.replay_trial(path, trial)
            self.assertTrue(result['success'], result)
            self.assertGreaterEqual(result['processed_frames'], 2)


if __name__ == '__main__':
    unittest.main()
