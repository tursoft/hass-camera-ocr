"""Frame capture: URL building, HTTP snapshot errors, and credentials kept out of logs."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import requests

import processor as processor_module


class TestAuthenticatedUrl:
    @pytest.mark.parametrize(
        ("url", "user", "password", "expected"),
        [
            ("rtsp://10.0.0.5:554/s1", "admin", "pw", "rtsp://admin:pw@10.0.0.5:554/s1"),
            ("rtsp://10.0.0.5:554/s1", "", "", "rtsp://10.0.0.5:554/s1"),
            ("rtsp://u:p@10.0.0.5/s1", "admin", "pw", "rtsp://u:p@10.0.0.5/s1"),
            ("10.0.0.5/s1", "admin", "pw", "10.0.0.5/s1"),
        ],
    )
    def test_get_authenticated_url(self, processor, make_camera, url, user, password, expected):
        cam = make_camera(stream_url=url, username=user, password=password)
        assert processor.get_authenticated_url(cam) == expected

    @pytest.mark.parametrize(
        ("url", "expected"),
        [("http://cam/snapshot.jpg", True), ("http://cam/snap.JPEG?x=1", True), ("http://cam/video.mjpg", False)],
    )
    def test_is_static_image_url(self, processor, url, expected):
        assert processor._is_static_image_url(url) is expected


def _response(status: int, content: bytes = b""):
    resp = requests.Response()
    resp.status_code = status
    resp._content = content
    return resp


class TestHttpSnapshot:
    def test_success_decodes_image(self, processor, monkeypatch):
        ok, png = cv2.imencode(".png", np.full((20, 30, 3), 200, np.uint8))
        monkeypatch.setattr(processor_module.requests, "get", lambda *a, **k: _response(200, png.tobytes()))
        frame, error = processor._capture_http_image("http://cam/snapshot.jpg")
        assert error is None
        assert frame.shape == (20, 30, 3)

    @pytest.mark.parametrize(
        ("status", "message"),
        [(401, "Authentication failed"), (403, "Access forbidden"), (404, "URL not found"), (500, "HTTP error 500")],
    )
    def test_http_errors_report_the_real_status(self, processor, monkeypatch, status, message):
        monkeypatch.setattr(processor_module.requests, "get", lambda *a, **k: _response(status))
        frame, error = processor._capture_http_image("http://cam/snapshot.jpg", "admin", "pw")
        assert frame is None
        assert error.startswith(message)

    def test_timeout(self, processor, monkeypatch):
        def raise_timeout(*a, **k):
            raise requests.exceptions.Timeout()

        monkeypatch.setattr(processor_module.requests, "get", raise_timeout)
        assert processor._capture_http_image("http://cam/x.jpg") == (None, "Connection timeout - server did not respond")

    def test_undecodable_body(self, processor, monkeypatch):
        monkeypatch.setattr(processor_module.requests, "get", lambda *a, **k: _response(200, b"not an image"))
        assert processor._capture_http_image("http://cam/x.jpg") == (None, "Failed to decode image data")


class TestCredentialsNotLogged:
    def test_rtsp_password_not_in_logs(self, processor, make_camera, monkeypatch, caplog):
        cap = MagicMock()
        cap.isOpened.return_value = False
        monkeypatch.setattr(processor_module.cv2, "VideoCapture", lambda *a, **k: cap)
        cam = make_camera(stream_url="rtsp://192.168.1.50:554/stream1", username="admin", password="S3cretPw")

        with caplog.at_level(logging.DEBUG):
            frame, error = processor.capture_frame(cam)

        assert frame is None
        assert error
        assert "S3cretPw" not in caplog.text
        assert "192.168.1.50" in caplog.text  # the host is still useful for troubleshooting

    def test_http_password_not_in_logs(self, processor, make_camera, monkeypatch, caplog):
        monkeypatch.setattr(processor_module.requests, "get", lambda *a, **k: _response(404))
        cam = make_camera(stream_url="http://192.168.1.50/snapshot.jpg", username="admin", password="S3cretPw")
        with caplog.at_level(logging.DEBUG):
            processor.capture_frame(cam)
        assert "S3cretPw" not in caplog.text
