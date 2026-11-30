from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage


class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(QImage)
    status_signal = pyqtSignal(str, str)
    error_signal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._run_flag = True

    def run(self):
        try:
            from vision_microservice import main_vision_service as vms
        except ImportError as e:
            err = f"Error importing vision microservice: {e}"
            print(f"[Dhatri Vision] {err}")
            self.error_signal.emit(err)
            return

        def _on_status(state: str, message: str):
            self.status_signal.emit(state, message)
            if state in ("CAMERA_ERROR", "MODEL_ERROR") and message:
                self.error_signal.emit(message)

        vms.register_status_callback(_on_status)
        try:
            print("[Dhatri Vision] Connecting to Vision Microservice...", flush=True)
            vms.start_workers()
            print("[Dhatri Vision] Subscribed to vision data stream.", flush=True)

            while self._run_flag:
                if vms.shutdown_event.is_set():
                    break

                frame = vms.get_annotated_frame(timeout=0.1)
                if frame is None:
                    continue

                h, w, ch = frame.shape
                bytes_per_line = ch * w
                qt_img = QImage(
                    frame.data, w, h, bytes_per_line, QImage.Format.Format_BGR888
                )
                self.change_pixmap_signal.emit(qt_img.copy())
        finally:
            vms.unregister_status_callback(_on_status)
            print("[Dhatri Vision] Stopping microservice threads...", flush=True)
            vms.stop_workers()
            print("[Dhatri Vision] Camera released by microservice.", flush=True)

    def stop(self):
        self._run_flag = False
        self.wait(4000)
