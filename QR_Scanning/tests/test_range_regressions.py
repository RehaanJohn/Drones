"""Regressions for small symbols, recovery scheduling, fusion and capture integrity."""
from pathlib import Path
from types import SimpleNamespace
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scanner
import distant
import tracking
import pipeline
import realtime
from benchmark import synthetic_cases


class RangeRegressionTests(unittest.TestCase):
    @unittest.skipIf(scanner.zxingcpp is None, 'ZXing required for distant recovery')
    def test_blurred_rotated_finder_cores_without_texture_proposals(self):
        qr = cv2.QRCodeEncoder_create().encode('784')
        page = cv2.resize(qr, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        image = np.full((360, 640), 105, np.uint8)
        image[80:180, 320:420] = np.uint8(90 + page*.5)
        rotation = cv2.getRotationMatrix2D((370, 130), 23, 1)
        image = cv2.warpAffine(image, rotation, (640, 360), borderValue=105)
        image = cv2.GaussianBlur(image, (0, 0), 1.5)
        scores = np.zeros((45, 80), np.float32)
        found = distant.recover_small_qr(image, scores, scanner.zxingcpp, 4, time.perf_counter()+1)
        self.assertEqual([text for text, _ in found], ['784'])
        np.testing.assert_allclose(found[0][1].mean(axis=0), [370, 130], atol=2)

    @unittest.skipIf(scanner.zxingcpp is None, 'ZXing required for distant recovery')
    def test_rotated_low_contrast_page_maps_to_native_coordinates(self):
        engine = realtime.RecoveryScanner({})
        for payload in ('055', 'https://example.com'):
            with self.subTest(payload=payload):
                qr = cv2.QRCodeEncoder_create().encode(payload)
                source = cv2.resize(qr, None, fx=16, fy=16, interpolation=cv2.INTER_NEAREST)
                page = cv2.resize(source, (60, 60), interpolation=cv2.INTER_AREA)
                image = np.full((360, 640), 75, np.uint8)
                image[100:160, 340:400] = np.uint8(180 + page*.25)
                rotation = cv2.getRotationMatrix2D((370, 130), 32, 1)
                image = cv2.warpAffine(image, rotation, (640, 360), borderValue=75)
                original = image.copy()
                found = engine.tracker.read_distant(image, time.perf_counter()+1)
                self.assertEqual([text for text, _ in found], [payload])
                np.testing.assert_allclose(found[0][1].mean(axis=0), [370, 130], atol=2)
                np.testing.assert_array_equal(image, original)

    def test_default_fast_scanner_accepts_nearby_url_text_and_digits(self):
        for payload in ('https://qr-codes.io/zuabFE', '12', 'ordinary text'):
            with self.subTest(payload=payload):
                qr = cv2.QRCodeEncoder_create().encode(payload)
                qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
                image = np.full((1080, 1920), 170, np.uint8)
                image[300:620, 770:1090] = cv2.resize(qr, (320,320), interpolation=cv2.INTER_NEAREST)
                observations = realtime.FastScanner({}).observe(image, 1, 1)
                self.assertTrue(any(o['confirmed'] and o['payload'] == payload for o in observations))

    @unittest.skipIf(scanner.zxingcpp is None, 'ZXing required for tiny URL decoder regression')
    def test_tiny_url_survives_clutter_and_native_resampling(self):
        payload = 'https://qr-codes.io/zuabFE'
        qr = cv2.QRCodeEncoder_create().encode(payload)
        ys, xs = np.where(qr == 0)
        qr = cv2.copyMakeBorder(qr[ys.min():ys.max()+1, xs.min():xs.max()+1], 4, 4, 4, 4,
                                cv2.BORDER_CONSTANT, value=255)
        source = cv2.resize(qr, None, fx=12, fy=12, interpolation=cv2.INTER_NEAREST)
        rng = np.random.default_rng(18)
        image = np.full((1080, 1920), 155, np.uint8)
        for x,y,w,h in ((30,40,580,320), (1100,680,610,360), (100,620,410,360)):
            texture = rng.integers(45,210,(h//4,w//4),dtype=np.uint8)
            image[y:y+h, x:x+w] = cv2.resize(texture, (w,h), interpolation=cv2.INTER_NEAREST)
        image[480:516, 950:986] = cv2.resize(source, (36,36), interpolation=cv2.INTER_AREA)
        observations = realtime.FastScanner({'fast_budget_ms': 300}).observe(image, 1, 1)
        self.assertTrue(any(o['confirmed'] and o['payload'] == payload for o in observations))

    def test_small_track_does_not_merge_with_large_overlapping_texture(self):
        engine = realtime.FastScanner({})
        small = np.float32([[100,100], [140,100], [140,140], [100,140]])
        large = np.float32([[0,0], [300,0], [300,300], [0,300]])
        first = engine.tracker._associate(small, 1)
        second = engine.tracker._associate(large, 1)
        self.assertNotEqual(first.id, second.id)
        np.testing.assert_array_equal(first.corners, small)
        self.assertLess(realtime.fast_track_priority(first), realtime.fast_track_priority(second))

    @unittest.skipIf(scanner.zxingcpp is None, 'ZXing required for native deblur regression')
    def test_fast_decoder_recovers_small_motion_blurred_symbol(self):
        _, frame, expected, details = next(c for c in synthetic_cases() if c[0] == '41px_motion')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        original = gray.copy()
        engine = realtime.FastScanner({'qr_modules': details['modules'], 'fast_budget_ms': 300})
        observations = engine.observe(gray, 1, 1)
        self.assertTrue(any(o['confirmed'] and o['payload'] in expected and o['method'] == 'fast/deblur'
                            for o in observations))
        np.testing.assert_array_equal(gray, original)

    def test_finder_patterns_localize_small_qr_amid_large_texture_regions(self):
        rng = np.random.default_rng(43)
        image = np.full((1080, 1920), 140, np.uint8)
        for x, y, width, height in ((15,10,620,550), (700,200,480,650), (1300,20,550,500), (40,650,500,380)):
            texture = rng.integers(25, 230, (height//3, width//3), dtype=np.uint8)
            image[y:y+height, x:x+width] = cv2.resize(texture, (width,height), interpolation=cv2.INTER_NEAREST)
        payload = 'small-target'
        qr = cv2.QRCodeEncoder_create().encode(payload)
        ys, xs = np.where(qr == 0)
        qr = cv2.copyMakeBorder(qr[ys.min():ys.max()+1, xs.min():xs.max()+1], 4,4,4,4,
                                cv2.BORDER_CONSTANT, value=255)
        image[575:621, 1205:1251] = cv2.resize(qr, (46,46), interpolation=cv2.INTER_AREA)
        center = np.array([1228,598])
        self.assertTrue(any(np.linalg.norm(points.mean(axis=0)-center) < 30
                            for points, _ in tracking.CandidateFinder().find(image)))
        self.assertTrue(any(np.linalg.norm(points.mean(axis=0)-center) < 10
                            for points in tracking.finder_pattern_regions(image)))
        engine = realtime.RecoveryScanner({'budget_ms': 500, 'qr_modules': 21})
        original_read = engine.tracker._read
        def read(view, *args, **kwargs):
            return [] if view.shape == image.shape else original_read(view, *args, **kwargs)
        # Exercise the contour fallback even if the grid sampler can read this target.
        with patch.object(engine.tracker, '_read', side_effect=read), \
                patch.object(engine.tracker, 'read_distant', return_value=[]):
            observations = engine.observe(image, 1, 1)
        self.assertTrue(any(o['confirmed'] and o['payload'] == payload and
                            o['method'] == 'recovery/finder-pattern' for o in observations))

    @unittest.skipIf(scanner.zxingcpp is None, 'ZXing required for grid recovery')
    def test_distant_grid_uses_current_pixels_and_maps_back_to_frame(self):
        engine = realtime.RecoveryScanner({'budget_ms': 1000})
        for payload in ('07', 'A-B', '938'):
            with self.subTest(payload=payload):
                image = np.full((360, 640), 63, np.uint8)
                qr = cv2.QRCodeEncoder_create().encode(payload)
                source = cv2.resize(qr, None, fx=12, fy=12, interpolation=cv2.INTER_NEAREST)
                image[70:103, 380:413] = cv2.resize(source, (33, 33), interpolation=cv2.INTER_AREA)
                engine.reset()
                with patch.object(engine.tracker, '_read', return_value=[]):
                    observations = engine.observe(image, 1, 1)
                self.assertEqual([o['payload'] for o in observations if o['confirmed']], [payload])
                self.assertEqual(observations[0]['method'], 'recovery/distant')
                np.testing.assert_allclose(np.mean(observations[0]['corners'], axis=0), [396, 86], atol=1)
        # Three finders alone must never count as a decode.
        image.fill(200)
        for x, y in ((70, 70), (98, 70), (70, 98)):
            image[y:y+14, x:x+14] = 0
            image[y+2:y+12, x+2:x+12] = 255
            image[y+4:y+10, x+4:x+10] = 0
        self.assertEqual(engine.tracker.read_distant(image, time.perf_counter()+1), [])

    def test_fast_full_frame_fallback_reads_nearby_rotated_code_without_candidates(self):
        engine = realtime.FastScanner({})
        payload = 'nearby-rotated'
        qr = cv2.QRCodeEncoder_create().encode(payload)
        qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        patch_image = np.full((300, 300), 255, np.uint8)
        patch_image[50:250, 50:250] = cv2.resize(qr, (200, 200), interpolation=cv2.INTER_NEAREST)
        patch_image = cv2.warpAffine(patch_image, cv2.getRotationMatrix2D((150, 150), 35, 1),
                                     (300, 300), borderValue=255)
        image = np.full((1080, 1920), 170, np.uint8)
        image[300:600, 1250:1550] = patch_image
        with patch.object(engine.tracker.finder, 'find', return_value=[]):
            observations = engine.observe(image, 1, 1)
        self.assertTrue(any(o['confirmed'] and o['payload'] == payload and
                            o['method'] == 'fast/full' for o in observations))

    def test_recovery_failed_tiles_do_not_create_qr_tracks(self):
        engine = realtime.RecoveryScanner({'budget_ms': 1000})
        image = np.full((1080, 1920), 170, np.uint8)
        with patch.object(engine.tracker.finder, 'find', return_value=[]), \
                patch.object(engine.tracker, '_read', return_value=[]), \
                patch.object(engine.tracker, '_run', return_value=[]):
            for index in range(16):
                engine.observe(image, index, 1 + index*.05)
        self.assertEqual(engine.tracker.tracks, [])

    def test_optical_flow_builds_local_pyramids_and_preserves_coordinates(self):
        image = np.full((1080, 1920), 180, np.uint8)
        qr = cv2.resize(cv2.QRCodeEncoder_create().encode('local-flow'), (96, 96),
                        interpolation=cv2.INTER_NEAREST)
        image[300:396, 900:996] = qr
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 9], [0, 1, -6]]),
                                 (1920, 1080), borderValue=180)
        corners = np.float32([[900,300], [996,300], [996,396], [900,396]])
        with patch.object(cv2, 'calcOpticalFlowPyrLK', wraps=cv2.calcOpticalFlowPyrLK) as flow:
            mapped = realtime.follow_region(image, shifted, corners)
        np.testing.assert_allclose(mapped, corners + [9, -6], atol=1)
        self.assertTrue(all(max(call.args[0].shape) < 300 for call in flow.call_args_list))
        self.assertIsNone(realtime.follow_region(image, np.full_like(image, 180), corners))

    def test_small_candidate_gets_upscale_even_after_localization_budget(self):
        engine = realtime.FastScanner({'fast_budget_ms': .001})
        image = np.full((400, 640), 160, np.uint8)
        corners = np.float32([[50,50], [90,50], [90,90], [50,90]])
        with patch.object(engine.tracker.finder, 'find', return_value=[(corners, 100)]), \
                patch.object(engine.tracker, '_run', side_effect=[[], [('small', corners)]]) as run:
            observations = engine.observe(image, 1, 1)
        self.assertEqual([call.args[0] for call in run.call_args_list], ['crop', 'crop-up'])
        self.assertTrue(any(o['confirmed'] and o['payload'] == 'small' for o in observations))

    def test_small_recovery_candidate_is_upscaled_on_its_current_frame(self):
        engine = realtime.RecoveryScanner({'budget_ms': 1000})
        engine.job = 1
        image = np.full((400, 640), 160, np.uint8)
        points = np.float32([[100, 100], [140, 100], [140, 140], [100, 140]])
        with patch.object(engine.tracker.finder, 'find', return_value=[(points, 100)]), \
                patch.object(engine.tracker, '_read', return_value=[]), \
                patch.object(engine.tracker, '_run', return_value=[('12', points)]) as run:
            observations = engine.observe(image, 7, 10)
        self.assertEqual(run.call_args.args[0], 'crop-up')
        self.assertTrue(any(o['confirmed'] and o['payload'] == '12' and o['frame_id'] == 7
                            for o in observations))
        self.assertIsNone(engine.retry)
    def test_recovery_spends_spare_budget_on_additional_native_tiles(self):
        engine = realtime.RecoveryScanner({'budget_ms': 1000})
        engine.job = 3
        image = np.full((1080, 1920), 160, np.uint8)
        points = np.float32([[20,20], [60,20], [60,60], [20,60]])
        with patch.object(engine.tracker.finder, 'find', return_value=[]), \
                patch.object(engine.tracker, '_read', side_effect=[[], [('tile', points)]]) as read:
            observations = engine.observe(image, 1, 1)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(engine.cursor, 2)
        offset = engine.tiles[1][:2]
        np.testing.assert_allclose(observations[0]['corners'], points + offset)
        self.assertTrue(observations[0]['confirmed'])

    def test_reduced_preview_keeps_native_input_and_analysis_separate(self):
        current = np.full((1080, 1920), 90, np.uint8)
        source = np.full_like(current, 180)
        observation = dict(corners=[[200,200], [400,200], [400,400], [200,400]],
                           confirmed=True, payload='old', quality={'module_px_estimate': 3},
                           track_id=1, method='test')
        display = pipeline.live_overlay(current, (source, [observation], time.monotonic()), max_width=960)
        self.assertEqual(display.shape, (540, 960, 3))
        np.testing.assert_array_equal(display[100, 100], [90, 90, 90])
        np.testing.assert_array_equal(display[-10, -10], [180, 180, 180])
        self.assertTrue(np.all(current == 90))
        self.assertTrue(np.all(source == 180))

    def test_glare_recovery_decodes_veiled_qr_from_native_pixels(self):
        payload = 'GLARE-RECOVERY-01'
        qr = cv2.QRCodeEncoder_create().encode(payload)
        qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        qr = cv2.resize(qr, (96, 96), interpolation=cv2.INTER_NEAREST) / 255.
        y, x = np.mgrid[:96, :96] / 96.
        veil = .97 * np.exp(-((x - .65)**2 + (y - .45)**2) / (2 * .22**2))
        roi = np.uint8(255 * (qr * (1 - veil) + veil))
        restored = tracking.glare_recovery(roi, 21)
        detector = cv2.QRCodeDetector()
        raw = cv2.resize(roi, (192, 192), interpolation=cv2.INTER_CUBIC)
        enhanced = cv2.resize(restored, (192, 192), interpolation=cv2.INTER_CUBIC)
        self.assertTrue(tracking.has_veiling_glare(roi))
        self.assertEqual(detector.detectAndDecode(raw)[0], '')
        self.assertEqual(detector.detectAndDecode(enhanced)[0], payload)
        clipped = np.full_like(roi, 255)
        self.assertFalse(tracking.has_veiling_glare(clipped))
        np.testing.assert_array_equal(tracking.glare_recovery(clipped, 21), clipped)

    def test_local_glare_retry_survives_a_scheduled_tile(self):
        engine = realtime.RecoveryScanner({})
        image = np.full((192, 192), 80, np.uint8)
        image[48:96, 48:96] = np.tile(np.repeat([175, 225], 2), (48, 12))
        self.assertLess(image.mean(), 170)
        engine.job = 2
        with patch.object(engine.tracker.finder, 'find', return_value=[]), \
                patch.object(engine.tracker, '_read', return_value=[]), \
                patch.object(engine.tracker, '_run', return_value=[]) as run:
            engine.observe(image, 1, 10)
            engine.observe(np.zeros_like(image), 2, 10.05)
            self.assertEqual(engine.last_stats['discovery_job'], 'tile')
            engine.observe(np.zeros_like(image), 3, 10.1)
        self.assertEqual(run.call_args.args[0], 'glare')
        self.assertEqual(engine.last_source[1], 1)
        np.testing.assert_array_equal(run.call_args.args[2], image)

    def test_five_real_codes_do_not_starve_fifth_detection(self):
        frame = np.full((1080, 1920), 180, np.uint8)
        expected = {f'CODE-{i}' for i in range(5)}
        for i, payload in enumerate(sorted(expected)):
            qr = cv2.resize(cv2.QRCodeEncoder_create().encode(payload), (180, 180),
                            interpolation=cv2.INTER_NEAREST)
            x = 60 + 360 * i
            frame[200:380, x:x + 180] = qr
        engine = scanner.QRScanner()
        found = set()
        for i in range(9):
            found.update(engine.decode(frame))
        self.assertEqual(found, expected)
        self.assertGreater(engine.cursor, 0)

    def test_cheap_failed_full_search_still_visits_tiles(self):
        engine = scanner.QRScanner(Mock(), budget_ms=300)
        points = np.float32([[30,30],[100,30],[100,100],[30,100]])
        with patch.object(engine.tracker.finder, 'find', return_value=[(points, 100)]), \
                patch.object(engine.tracker, '_run', return_value=[]), \
                patch.object(engine.tracker, '_read', return_value=[]), \
                patch.object(engine.tracker, '_read_wechat', return_value=[]):
            for i in range(10):
                engine.observe(np.full((300,500),180,np.uint8), i, 10 + i * .1)
        self.assertGreater(engine.cursor, 0)

    def test_identical_crops_fuse_without_darkening_or_input_mutation(self):
        roi = np.random.default_rng(7).integers(20,235,(60,60),dtype=np.uint8)
        track = tracking.Track(1, np.float32([[0,0],[60,0],[60,60],[0,60]]), 0)
        track.crops.extend([roi.copy(), roi.copy(), roi.copy()])
        engine = scanner.QRScanner(Mock())
        fused, _ = engine.tracker._fuse(track, roi, 2)
        expected = cv2.resize(roi, (120,120), interpolation=cv2.INTER_CUBIC)
        self.assertLess(np.abs(fused.astype(float) - expected).mean(), 1)
        for crop in track.crops:
            np.testing.assert_array_equal(crop, roi)

    def test_small_isolated_codes_are_localized_without_global_percentile_gate(self):
        finder = tracking.CandidateFinder()
        for size in (40, 60, 80, 100):
            with self.subTest(size=size):
                qr = cv2.resize(cv2.QRCodeEncoder_create().encode('DRONE-01'), (size,size),
                                interpolation=cv2.INTER_NEAREST)
                frame = np.full((1080,1920),180,np.uint8)
                frame[475:475+size,610:610+size] = qr
                candidates = finder.find(frame)
                self.assertTrue(candidates)
                center = np.float32([610+size/2,475+size/2])
                self.assertTrue(any(np.linalg.norm(p.mean(axis=0)-center) < size/2 for p, _ in candidates))

    def test_lighting_disabled_excludes_all_crop_and_fusion_corrections(self):
        engine = scanner.QRScanner(Mock(), lighting=False, budget_ms=500)
        points = np.float32([[30,30],[100,30],[100,100],[30,100]])
        with patch.object(engine.tracker.finder, 'find', return_value=[(points, 100)]), \
                patch.object(engine.tracker, '_run', return_value=[]) as run, \
                patch.object(engine.tracker, '_discover', return_value=False):
            for i in range(8):
                engine.observe(np.full((300,500),180,np.uint8), i, 10 + i*.1)
        self.assertFalse(tracking.LIGHTING_RECIPES.intersection(c.args[0] for c in run.call_args_list))
        roi = np.random.default_rng(3).integers(0,255,(30,30),dtype=np.uint8)
        track = tracking.Track(1, points, 0)
        track.crops.extend([roi,roi])
        with patch.object(engine.tracker, '_decode_roi', return_value=[]) as decode:
            engine.tracker._run('fuse',track,roi,(0,0),2)
        self.assertEqual(decode.call_count, 1)

    def test_successful_upscale_retried_on_next_capture_for_confirmation(self):
        engine = scanner.QRScanner(Mock(), confirm_frames=2, budget_ms=500)
        points = np.float32([[30,30],[100,30],[100,100],[30,100]])
        with patch.object(engine.tracker.finder, 'find', return_value=[(points, 100)]), \
                patch.object(engine.tracker, '_run', side_effect=lambda name,*a: [('tiny',points)] if name=='crop-up' else []), \
                patch.object(engine.tracker, '_discover', return_value=False):
            first = engine.observe(np.full((300,500),180,np.uint8), 1, 10)
            second = engine.observe(np.full((300,500),180,np.uint8), 2, 10.1)
        self.assertFalse(first[0]['confirmed'])
        self.assertTrue(second[0]['confirmed'])

    def test_real_shadow_wechat_recovery_confirms_on_next_frame(self):
        _, frame, _, _ = next(c for c in synthetic_cases() if c[0] == '90px_shadow')
        engine = scanner.QRScanner(confirm_frames=2, budget_ms=500)
        first = engine.observe(frame, 1, 10)
        self.assertTrue(any(o['payload'] == 'DRONE-01' for o in first))
        second = engine.observe(frame, 2, 10.1)
        self.assertTrue(any(o['confirmed'] and o['payload'] == 'DRONE-01' for o in second))

    def test_blank_image_does_not_create_candidates_or_payloads(self):
        engine = scanner.QRScanner()
        for brightness in (0, 80, 255):
            frame = np.full((300,500),brightness,np.uint8)
            self.assertEqual(engine.decode(frame), [])
            self.assertEqual(engine.last_stats['candidates'], 0)


class SharedFrameTests(unittest.TestCase):
    def test_yuyv_gray_capture_extracts_luma_without_jpeg(self):
        packed = np.array([[[10, 128], [20, 128], [30, 80], [40, 160]]], np.uint8)
        mode = {'fourcc': 'YUYV', 'width': 4, 'height': 1}
        gray = pipeline._gray_payload(packed, mode)
        np.testing.assert_array_equal(gray, [[10,20,30,40]])
        self.assertTrue(gray.flags.c_contiguous)
        self.assertIsNone(pipeline._gray_payload(packed[:, :2], mode))

    def test_mjpeg_extra_bytes_can_leave_decoded_pixels_intact(self):
        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        _, encoded = cv2.imencode('.jpg', image)
        self.assertEqual(bytes(encoded[-2:]), b'\xff\xd9')
        padded = np.concatenate((encoded[:-2], np.full(1100, 23, np.uint8), encoded[-2:]))
        mode = {'fourcc': 'MJPG', 'width': 16, 'height': 16}
        ordinary = pipeline._gray_payload(encoded.reshape(1, -1), mode)
        warned = pipeline._gray_payload(padded.reshape(1, -1), mode)
        np.testing.assert_array_equal(warned, ordinary)

    def make_capture(self):
        capture = pipeline.ProcessCapture({})
        capture.slot_bytes = 16
        capture.shm = SimpleNamespace(buf=bytearray(range(16)))
        capture.slot_locks = [threading.Lock()]
        capture.slot_versions = [2]
        return capture

    def test_overwritten_slot_is_rejected_not_relabelled_with_old_timestamp(self):
        capture = self.make_capture()
        self.assertIsNone(capture._copy_shared_frame((0,(4,4),1)))
        frame = capture._copy_shared_frame((0,(4,4),2))
        np.testing.assert_array_equal(frame,np.arange(16,dtype=np.uint8).reshape(4,4))
        capture.shm.buf[:] = bytes(16)
        self.assertEqual(int(frame.sum()),120)  # Parent owns a stable copy.

    def test_reader_waits_for_writer_then_rechecks_generation(self):
        capture = self.make_capture()
        lock = capture.slot_locks[0]
        lock.acquire()
        results = []
        thread = threading.Thread(target=lambda: results.append(capture._copy_shared_frame((0,(4,4),2))))
        thread.start()
        capture.slot_versions[0] = 3
        lock.release()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(results,[None])


if __name__ == '__main__':
    unittest.main()
