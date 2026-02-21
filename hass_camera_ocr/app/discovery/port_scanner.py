"""Port scanning for camera discovery."""

import socket

import requests

from config import logger
from discovery.onvif_discovery import ONVIFDiscovery


class PortScanner:
    """Scan network for cameras by checking common RTSP/HTTP ports."""

    # Common camera ports
    RTSP_PORTS = [554, 8554, 10554]
    HTTP_PORTS = [80, 8080, 8000, 8888, 443, 8443]
    CAMERA_PORTS = [2020, 1935]  # 2020 is Tapo, 1935 is RTMP

    # Camera detection keywords in HTTP responses
    CAMERA_KEYWORDS = ['camera', 'ipcam', 'nvr', 'dvr', 'hikvision', 'dahua', 'tapo',
                       'reolink', 'amcrest', 'foscam', 'onvif', 'rtsp', 'streaming',
                       'video', 'webcam', 'tp-link', 'tplink', 'surveillance']

    @classmethod
    def scan_network(cls, timeout: float = 0.5) -> list:
        """Scan local network for cameras by port scanning and HTTP detection."""
        cameras = []

        # Get local network range
        try:
            # Get local IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()

            # Calculate network range (assume /24)
            ip_parts = local_ip.split('.')
            base_ip = '.'.join(ip_parts[:3])
            logger.info(f"Scanning network {base_ip}.0/24 for cameras...")

            all_ports = cls.RTSP_PORTS + cls.HTTP_PORTS + cls.CAMERA_PORTS

            # Scan common IP ranges for cameras
            def check_ip(ip):
                open_ports = []
                for port in all_ports:
                    try:
                        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        sock.settimeout(timeout)
                        result = sock.connect_ex((ip, port))
                        sock.close()

                        if result == 0:
                            open_ports.append(port)
                    except:
                        pass
                return {'ip': ip, 'ports': open_ports} if open_ports else None

            # Scan in parallel using threads
            from concurrent.futures import ThreadPoolExecutor, as_completed

            ips_to_scan = [f"{base_ip}.{i}" for i in range(1, 255)]
            found = []

            with ThreadPoolExecutor(max_workers=100) as executor:
                futures = {executor.submit(check_ip, ip): ip for ip in ips_to_scan}
                for future in as_completed(futures, timeout=60):
                    try:
                        result = future.result()
                        if result and result['ports']:
                            found.append(result)
                            logger.debug(f"Found open ports on {result['ip']}: {result['ports']}")
                    except:
                        pass

            logger.info(f"Port scan found {len(found)} devices with open ports")

            # Analyze found devices to identify cameras
            def identify_camera(item):
                ip = item['ip']
                ports = item['ports']

                # Check if any RTSP port is open - likely a camera
                rtsp_port = next((p for p in ports if p in cls.RTSP_PORTS), None)

                # Check HTTP for camera indicators
                http_port = next((p for p in ports if p in cls.HTTP_PORTS), None)
                manufacturer = ""
                is_camera = rtsp_port is not None

                if http_port and not is_camera:
                    # Try to detect camera by HTTP response
                    try:
                        url = f"http://{ip}:{http_port}/"
                        response = requests.get(url, timeout=2, allow_redirects=True)
                        content = response.text.lower()
                        headers = str(response.headers).lower()

                        # Check for camera keywords
                        for keyword in cls.CAMERA_KEYWORDS:
                            if keyword in content or keyword in headers:
                                is_camera = True
                                break

                        # Detect manufacturer
                        if 'tapo' in content or 'tp-link' in content or 'tplink' in headers:
                            manufacturer = "TP-Link Tapo"
                            is_camera = True
                        elif 'hikvision' in content or 'hikvision' in headers:
                            manufacturer = "Hikvision"
                            is_camera = True
                        elif 'dahua' in content or 'dahua' in headers:
                            manufacturer = "Dahua"
                            is_camera = True
                        elif 'reolink' in content or 'reolink' in headers:
                            manufacturer = "Reolink"
                            is_camera = True
                        elif 'amcrest' in content or 'amcrest' in headers:
                            manufacturer = "Amcrest"
                            is_camera = True
                        elif 'foscam' in content:
                            manufacturer = "Foscam"
                            is_camera = True

                    except:
                        pass

                # Also check for Tapo-specific port 2020
                if 2020 in ports:
                    manufacturer = "TP-Link Tapo"
                    is_camera = True

                if is_camera:
                    return {
                        'ip': ip,
                        'ports': ports,
                        'rtsp_port': rtsp_port or 554,
                        'http_port': http_port,
                        'manufacturer': manufacturer
                    }
                return None

            # Identify cameras in parallel
            with ThreadPoolExecutor(max_workers=20) as executor:
                futures = {executor.submit(identify_camera, item): item for item in found}
                for future in as_completed(futures, timeout=30):
                    try:
                        result = future.result()
                        if result:
                            ip = result['ip']
                            if ip == local_ip:
                                continue

                            manufacturer = result['manufacturer']
                            rtsp_port = result['rtsp_port']
                            rtsp_url = ONVIFDiscovery._generate_rtsp_url(ip, manufacturer)

                            cameras.append({
                                'ip': ip,
                                'port': rtsp_port,
                                'http_port': result.get('http_port'),
                                'manufacturer': manufacturer or 'Unknown',
                                'model': '',
                                'name': f"{manufacturer or 'Camera'} @ {ip}",
                                'stream_url': rtsp_url
                            })
                            logger.info(f"Identified camera at {ip} ({manufacturer or 'Unknown'})")
                    except:
                        pass

            logger.info(f"Port scan identified {len(cameras)} cameras")

        except Exception as e:
            logger.error(f"Port scan error: {e}")

        return cameras
