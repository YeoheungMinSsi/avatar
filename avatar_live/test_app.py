"""창과 실제 웹캠 없이 작업 순서를 강제로 교차시켜 종료와 중지 동작을 검증한다."""
from collections import deque
from threading import Event
import time
import unittest
from unittest.mock import MagicMock, patch

import cv2

from . import tracking

try:
    import tkinter
except ImportError:
    tkinter = None


@unittest.skipIf(tkinter is None, "데스크톱 앱에는 Tkinter가 필요합니다.")
class AppLifecycleTests(unittest.TestCase):
    def setUp(self):
        from . import app

        root = MagicMock()
        self.pending = deque()
        root.after.side_effect = lambda ms, callback: self.pending.append(callback)
        self.errors = self.enterContext(patch.object(app.messagebox, "showerror"))
        self.capture = self.enterContext(patch.object(cv2, "VideoCapture"))
        self.tracker = self.enterContext(patch.object(tracking, "Tracker"))
        with patch.object(app, "styles"), patch.object(app.tk, "DoubleVar"), \
                patch.object(app.tk, "BooleanVar"), patch.object(app.AvatarApp, "_build"), \
                patch.object(app.AvatarApp, "_idle"), patch.object(app.AvatarApp, "_controls"):
            self.app = app.AvatarApp(root)
        for name in ("pick", "example", "box_option", "camera", "start", "calibrate", "slider",
                     "canvas", "status", "name", "device", "_idle", "_next"):
            setattr(self.app, name, MagicMock())
        self.app.tabs = {}
        self.app.camera.get.return_value = "0"
        self.entered, self.resume = Event(), Event()
        self.addCleanup(self.cleanup_app)

    def cleanup_app(self):
        self.resume.set()
        self.app.close()
        self.app.loader.shutdown(wait=True)
        self.app.worker.shutdown(wait=True)

    def block(self, result):
        self.entered.set()
        if not self.resume.wait(5):
            raise TimeoutError("테스트 대기 시간 초과")
        return result

    def pump(self):
        deadline = time.monotonic()+3
        while self.pending:
            self.assertLess(time.monotonic(), deadline)
            self.pending.popleft()()
            time.sleep(.001)

    def test_app_and_command_picker_share_image_formats(self):
        from . import picker

        self.app.manual.get.return_value = False
        with patch("tkinter.filedialog.askopenfilename", return_value="그림.HEIC") as select, \
                patch("tkinter.Tk"), patch.object(self.app, "load") as load:
            self.app.choose()
            selected = picker.choose_image()
            load.assert_called_once_with(selected, None)
            self.assertEqual(selected.name, "그림.HEIC")
            self.assertEqual(select.call_count, 2)
            for call in select.call_args_list:
                self.assertEqual(call.kwargs["filetypes"], picker.IMAGE_FILETYPES)

    def test_close_during_tracker_load_does_not_open_camera(self):
        self.tracker.side_effect = lambda: self.block(MagicMock())
        self.app.toggle_camera()
        self.assertTrue(self.entered.wait(3))
        self.app.close()
        self.resume.set()
        self.app.worker.shutdown(wait=True)
        self.pump()
        self.capture.assert_not_called()
        self.app.root.destroy.assert_called_once()
        self.app._next.assert_not_called()

    def test_close_while_driver_opens_releases_camera_once(self):
        cap = MagicMock()
        self.capture.side_effect = lambda index: self.block(cap)
        self.app.toggle_camera()
        self.assertTrue(self.entered.wait(3))
        self.app.close()
        self.resume.set()
        self.app.worker.shutdown(wait=True)
        self.pump()
        cap.release.assert_called_once()
        cap.read.assert_not_called()
        self.app._next.assert_not_called()

    def start_loading(self):
        self.app.running = True
        cap = self.app.session.cap = MagicMock()
        self.app.session.prepare_character = lambda *args: self.block((MagicMock(), "portrait"))
        self.app.load(None)
        self.assertTrue(self.entered.wait(3))
        return cap

    def test_stop_during_image_load_keeps_result_without_reopening(self):
        cap = self.start_loading()
        self.app.start.state.assert_called_with(["!disabled"])
        self.app.toggle_camera()
        self.app.worker.submit(lambda: None).result(timeout=2)
        cap.release.assert_called_once()
        self.assertFalse(self.resume.is_set())
        self.resume.set()
        self.pump()
        self.assertFalse(self.app.running or self.app.busy or self.app.loading)
        self.assertEqual(self.app.portrait, "portrait")
        self.capture.assert_not_called()
        self.app._next.assert_not_called()
        self.errors.assert_not_called()

    def test_close_during_image_load_discards_result(self):
        cap = self.start_loading()
        self.app.close()
        self.app.worker.shutdown(wait=True)
        cap.release.assert_called_once()
        self.resume.set()
        self.app.loader.shutdown(wait=True)
        self.pump()
        self.assertIsNone(self.app.session.swap)
        self.app._next.assert_not_called()

    def test_failed_image_load_resumes_only_once(self):
        self.app.running = True
        self.app.session.prepare_character = MagicMock(side_effect=ValueError("failed"))
        self.app.load(None)
        self.pump()
        self.assertTrue(self.app.running)
        self.assertFalse(self.app.loading)
        self.errors.assert_called_once()
        self.app._next.assert_called_once()


if __name__ == "__main__":
    unittest.main()
