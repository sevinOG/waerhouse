"""Settings > Mobile. The switch starts and stops the phone server immediately."""

from __future__ import annotations

import io

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


_NOTE = (
    "The phone has to be on the same Tailscale network as this PC. "
    "The QR code is the address plus the pairing code. "
    "A home-screen install needs HTTPS: point the certificate and key at the files from "
    "`tailscale cert`, or put `tailscale serve` in front of this port. "
    "Plain HTTP still works for the app over the tailnet."
)


def _qr_png(text: str) -> bytes:
    if not text:
        return b""
    import segno

    buf = io.BytesIO()
    segno.make(text, error="m").save(buf, kind="png", scale=5, border=2)
    return buf.getvalue()


class MobileSettingsPanel(QWidget):
    def __init__(self, service=None, parent=None):
        super().__init__(parent)
        self.service = None
        self._applying = False
        self._filled = False
        self._qr_url = ""
        self.setObjectName("mobilePanel")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        card = QFrame()
        card.setProperty("card", "true")
        form = QFormLayout(card)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        self.toggle = QCheckBox("Let a paired phone open Waerhouse")
        self.toggle.setObjectName("mobileEnabled")
        self.toggle.toggled.connect(self._apply)
        form.addRow("", self.toggle)

        self.status = QLabel("Off")
        self.status.setObjectName("mobileStatus")
        self.status.setWordWrap(True)
        form.addRow("Status", self.status)

        self.port = QSpinBox()
        self.port.setObjectName("mobilePort")
        self.port.setRange(1, 65535)
        self.port.setValue(7488)
        self.port.editingFinished.connect(self._apply)
        form.addRow("Port", self.port)

        self.bound = QLabel("—")
        self.bound.setObjectName("mobileBound")
        self.bound.setWordWrap(True)
        self.bound.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("Listening on", self.bound)

        self.code = QLabel("—")
        self.code.setObjectName("mobilePairCode")
        form.addRow("Pairing code", self.code)

        self.expires = QLabel("")
        self.expires.setObjectName("mobilePairExpires")
        form.addRow("", self.expires)

        self.url = QLabel("")
        self.url.setObjectName("mobilePairUrl")
        self.url.setWordWrap(True)
        self.url.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("Address", self.url)

        self.qr = QLabel()
        self.qr.setObjectName("mobileQr")
        self.qr.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.qr.setVisible(False)
        form.addRow("QR", self.qr)
        self._qr_caption = form.labelForField(self.qr)
        if self._qr_caption is not None:
            self._qr_caption.setVisible(False)

        self.loopback = QCheckBox("Also listen on 127.0.0.1 (this PC only, for testing)")
        self.loopback.setObjectName("mobileLoopback")
        self.loopback.toggled.connect(self._apply)
        form.addRow("", self.loopback)

        self.cert = QLineEdit()
        self.cert.setObjectName("mobileTlsCert")
        self.cert.setPlaceholderText("Certificate from tailscale cert (optional)")
        self.cert.editingFinished.connect(self._apply)
        cert_btn = QPushButton("Browse")
        cert_btn.setObjectName("mobileTlsCertBrowse")
        cert_btn.clicked.connect(lambda: self._browse(self.cert, "Certificate"))
        cert_row = QHBoxLayout()
        cert_row.addWidget(self.cert, 1)
        cert_row.addWidget(cert_btn)
        form.addRow("TLS certificate", cert_row)

        self.key = QLineEdit()
        self.key.setObjectName("mobileTlsKey")
        self.key.setPlaceholderText("Private key (optional)")
        self.key.editingFinished.connect(self._apply)
        key_btn = QPushButton("Browse")
        key_btn.setObjectName("mobileTlsKeyBrowse")
        key_btn.clicked.connect(lambda: self._browse(self.key, "Private key"))
        key_row = QHBoxLayout()
        key_row.addWidget(self.key, 1)
        key_row.addWidget(key_btn)
        form.addRow("TLS key", key_row)

        self.note = QLabel(_NOTE)
        self.note.setObjectName("mobileTlsNote")
        self.note.setWordWrap(True)
        form.addRow("", self.note)
        root.addWidget(card)

        devices_card = QFrame()
        devices_card.setProperty("card", "true")
        devices_box = QVBoxLayout(devices_card)
        devices_box.setContentsMargins(12, 12, 12, 12)
        title = QLabel("PAIRED PHONES")
        title.setObjectName("PanelTitle")
        devices_box.addWidget(title)
        self.devices = QListWidget()
        self.devices.setObjectName("mobileDevices")
        self.devices.setFixedHeight(120)
        devices_box.addWidget(self.devices)
        self.revoke = QPushButton("Revoke")
        self.revoke.setObjectName("mobileRevoke")
        self.revoke.clicked.connect(self._revoke)
        devices_box.addWidget(self.revoke)
        root.addWidget(devices_card)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        if service is not None:
            self.bind(service)
        else:
            self.refresh()

    def bind(self, service) -> None:
        if self.service is not None:
            try:
                self.service.changed.disconnect(self.refresh)
            except (RuntimeError, TypeError):
                pass
        self.service = service
        self._filled = False
        if service is not None:
            service.changed.connect(self.refresh)
        self.refresh()

    def _browse(self, field: QLineEdit, title: str) -> None:
        path, _filt = QFileDialog.getOpenFileName(self, title, field.text().strip())
        if path:
            field.setText(path)
            self._apply()

    def _apply(self, *_args) -> None:
        if self._applying:
            return
        if self.service is None:
            self.status.setText("Mobile access is not available in this window.")
            self.toggle.blockSignals(True)
            self.toggle.setChecked(False)
            self.toggle.blockSignals(False)
            return
        self._applying = True
        try:
            fields = {
                "mobile_enabled": self.toggle.isChecked(),
                "mobile_port": int(self.port.value()),
                "mobile_allow_loopback": self.loopback.isChecked(),
                "mobile_tls_cert": self.cert.text().strip(),
                "mobile_tls_key": self.key.text().strip(),
            }
            snap = self.service.save_and_apply(fields)
            self._show(snap)
        finally:
            self._applying = False

    def refresh(self) -> None:
        if self._applying:
            return
        if self.service is None:
            self._show({"desired": False, "running": False, "status": "Off", "addresses": [], "devices": []})
            return
        try:
            snap = self.service.snapshot()
        except Exception:
            return
        if not self._filled:
            self.port.blockSignals(True)
            self.loopback.blockSignals(True)
            self.cert.blockSignals(True)
            self.key.blockSignals(True)
            try:
                settings = {}
                try:
                    settings = self.service.runtime.host.store.settings()
                except Exception:
                    settings = {}
                self.port.setValue(int(settings.get("mobile_port") or snap.get("port") or 7488))
                self.loopback.setChecked(bool(settings.get("mobile_allow_loopback")))
                self.cert.setText(str(settings.get("mobile_tls_cert") or ""))
                self.key.setText(str(settings.get("mobile_tls_key") or ""))
            finally:
                self.port.blockSignals(False)
                self.loopback.blockSignals(False)
                self.cert.blockSignals(False)
                self.key.blockSignals(False)
            self._filled = True
        self._show(snap)

    def _show(self, snap: dict) -> None:
        self.toggle.blockSignals(True)
        self.toggle.setChecked(bool(snap.get("desired")))
        self.toggle.blockSignals(False)
        self.status.setText(str(snap.get("status") or "Off"))
        addresses = list(snap.get("addresses") or [])
        port = int(snap.get("port") or self.port.value() or 7488)
        if addresses:
            self.bound.setText("\n".join(f"{addr}:{port}" for addr in addresses))
        else:
            self.bound.setText("—")
        code = str(snap.get("code") or "")
        self.code.setText(code or "—")
        left = int(snap.get("code_expires_in") or 0)
        if code:
            minutes, seconds = divmod(max(0, left), 60)
            self.expires.setText(f"Expires in {minutes}:{seconds:02d}. It works once.")
        else:
            self.expires.setText("" if not snap.get("running") else "Waiting for a code.")
        url = str(snap.get("pair_url") or "")
        self.url.setText(url)
        if url != self._qr_url:
            self._qr_url = url
            self._set_qr(url)
        self.devices.clear()
        for row in snap.get("devices") or []:
            label = f"{row.get('name') or 'Phone'}  {row.get('id') or ''}"
            self.devices.addItem(label)
            self.devices.item(self.devices.count() - 1).setData(Qt.ItemDataRole.UserRole, row.get("id"))

    def _set_qr(self, url: str) -> None:
        if not url:
            self.qr.clear()
            self.qr.setVisible(False)
            if self._qr_caption is not None:
                self._qr_caption.setVisible(False)
            return
        try:
            raw = _qr_png(url)
        except Exception:
            self.qr.setVisible(True)
            if self._qr_caption is not None:
                self._qr_caption.setVisible(True)
            self.qr.setText("QR unavailable")
            return
        image = QImage.fromData(raw, "PNG")
        if image.isNull():
            self.qr.clear()
            self.qr.setVisible(False)
            if self._qr_caption is not None:
                self._qr_caption.setVisible(False)
            return
        self.qr.setVisible(True)
        if self._qr_caption is not None:
            self._qr_caption.setVisible(True)
        self.qr.setPixmap(QPixmap.fromImage(image).scaled(
            180, 180, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation,
        ))

    def _revoke(self) -> None:
        item = self.devices.currentItem()
        if item is None or self.service is None:
            return
        device_id = item.data(Qt.ItemDataRole.UserRole)
        if not device_id:
            return
        self.service.revoke(str(device_id))
        self.refresh()
