"""ONVIF WS-Discovery for cameras."""

import re
import uuid
import time
import socket
from typing import Optional

import requests

from config import logger


class ONVIFDiscovery:
    """ONVIF WS-Discovery for cameras."""

    MULTICAST_IP = "239.255.255.250"
    MULTICAST_PORT = 3702
    ONVIF_PORTS = [80, 8080, 8000, 8899, 2020, 5000]  # Common ONVIF ports

    WS_DISCOVERY_PROBE = '''<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
    xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
    xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
    xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
    <e:Header>
        <w:MessageID>uuid:{uuid}</w:MessageID>
        <w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
        <w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
    </e:Header>
    <e:Body>
        <d:Probe>
            <d:Types>dn:NetworkVideoTransmitter</d:Types>
        </d:Probe>
    </e:Body>
</e:Envelope>'''

    # ONVIF GetDeviceInformation for direct probe
    DEVICE_INFO_REQUEST = '''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
    <s:Body xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:xsd="http://www.w3.org/2001/XMLSchema">
        <GetDeviceInformation xmlns="http://www.onvif.org/ver10/device/wsdl"/>
    </s:Body>
</s:Envelope>'''

    @classmethod
    def discover(cls, timeout: float = 5.0) -> list:
        """Discover ONVIF cameras on the network using WS-Discovery."""
        cameras = []

        try:
            # Get local IP to determine network
            local_ip = cls._get_local_ip()
            logger.info(f"Local IP: {local_ip}")

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 4)
            sock.settimeout(1.0)  # Short timeout for each recv

            # Bind to local IP if available
            if local_ip:
                try:
                    sock.bind((local_ip, 0))
                except:
                    sock.bind(('', 0))
            else:
                sock.bind(('', 0))

            # Send probe multiple times for better reliability
            probe = cls.WS_DISCOVERY_PROBE.format(uuid=str(uuid.uuid4()))
            for _ in range(3):
                sock.sendto(probe.encode(), (cls.MULTICAST_IP, cls.MULTICAST_PORT))
                time.sleep(0.1)

            # Collect responses
            end_time = time.time() + timeout
            seen_ips = set()

            while time.time() < end_time:
                try:
                    data, addr = sock.recvfrom(65535)
                    ip = addr[0]

                    if ip in seen_ips:
                        continue
                    seen_ips.add(ip)

                    # Parse response
                    response = data.decode('utf-8', errors='ignore')
                    logger.debug(f"WS-Discovery response from {ip}")
                    camera = cls._parse_response(response, ip)
                    if camera:
                        cameras.append(camera)

                except socket.timeout:
                    continue
                except Exception as e:
                    logger.debug(f"Error receiving discovery response: {e}")
                    continue

            sock.close()

        except Exception as e:
            logger.error(f"WS-Discovery error: {e}")

        logger.info(f"WS-Discovery found {len(cameras)} cameras")
        return cameras

    @classmethod
    def probe_direct(cls, ips_to_probe: list, timeout: float = 2.0) -> list:
        """Directly probe IPs for ONVIF devices by trying GetDeviceInformation."""
        cameras = []
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def probe_ip(ip):
            for port in cls.ONVIF_PORTS:
                try:
                    url = f"http://{ip}:{port}/onvif/device_service"
                    response = requests.post(
                        url,
                        data=cls.DEVICE_INFO_REQUEST,
                        headers={'Content-Type': 'application/soap+xml; charset=utf-8'},
                        timeout=timeout,
                        auth=None
                    )
                    if response.status_code in [200, 401, 403]:
                        # 401/403 means ONVIF is there but needs auth
                        logger.info(f"ONVIF device found at {ip}:{port}")
                        return cls._parse_device_info(response.text, ip, port)
                except requests.exceptions.RequestException:
                    continue
                except Exception as e:
                    logger.debug(f"Probe error {ip}:{port}: {e}")
                    continue
            return None

        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = {executor.submit(probe_ip, ip): ip for ip in ips_to_probe}
            for future in as_completed(futures, timeout=30):
                try:
                    result = future.result()
                    if result:
                        cameras.append(result)
                except:
                    pass

        logger.info(f"Direct probe found {len(cameras)} ONVIF cameras")
        return cameras

    @classmethod
    def _parse_device_info(cls, response: str, ip: str, port: int) -> Optional[dict]:
        """Parse ONVIF GetDeviceInformation response."""
        manufacturer = ""
        model = ""

        # Try to extract manufacturer
        mfr_match = re.search(r'<[^>]*Manufacturer[^>]*>([^<]+)<', response)
        if mfr_match:
            manufacturer = mfr_match.group(1).strip()

        # Try to extract model
        model_match = re.search(r'<[^>]*Model[^>]*>([^<]+)<', response)
        if model_match:
            model = model_match.group(1).strip()

        # Detect by common patterns if not found
        if not manufacturer:
            if "Hikvision" in response or "hikvision" in response:
                manufacturer = "Hikvision"
            elif "Dahua" in response or "dahua" in response:
                manufacturer = "Dahua"
            elif "Tapo" in response or "TP-Link" in response:
                manufacturer = "TP-Link Tapo"
            elif "Reolink" in response or "reolink" in response:
                manufacturer = "Reolink"
            elif "Amcrest" in response:
                manufacturer = "Amcrest"

        rtsp_url = cls._generate_rtsp_url(ip, manufacturer)

        return {
            'ip': ip,
            'port': 554,
            'onvif_port': port,
            'manufacturer': manufacturer,
            'model': model,
            'name': f"{manufacturer or 'Camera'} @ {ip}" + (f" ({model})" if model else ""),
            'stream_url': rtsp_url
        }

    @classmethod
    def _get_local_ip(cls) -> Optional[str]:
        """Get the local IP address."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
            return local_ip
        except:
            return None

    @classmethod
    def _parse_response(cls, response: str, ip: str) -> Optional[dict]:
        """Parse WS-Discovery response."""
        try:
            # Extract XAddrs (service addresses)
            xaddrs_match = re.search(r'<[^>]*XAddrs[^>]*>([^<]+)<', response)

            # Try to extract manufacturer/model
            manufacturer = ""
            model = ""

            # Common patterns in responses
            if "Hikvision" in response or "hikvision" in response:
                manufacturer = "Hikvision"
            elif "Dahua" in response or "dahua" in response:
                manufacturer = "Dahua"
            elif "Tapo" in response or "TP-Link" in response:
                manufacturer = "TP-Link Tapo"
            elif "Reolink" in response or "reolink" in response:
                manufacturer = "Reolink"
            elif "Amcrest" in response:
                manufacturer = "Amcrest"

            # Generate RTSP URL based on manufacturer
            rtsp_url = cls._generate_rtsp_url(ip, manufacturer)

            return {
                'ip': ip,
                'port': 554,
                'manufacturer': manufacturer,
                'model': model,
                'name': f"{manufacturer or 'Camera'} @ {ip}",
                'stream_url': rtsp_url
            }

        except Exception as e:
            logger.debug(f"Error parsing response from {ip}: {e}")
            return None

    @staticmethod
    def _generate_rtsp_url(ip: str, manufacturer: str) -> str:
        """Generate RTSP URL based on manufacturer."""
        templates = {
            'Hikvision': f'rtsp://{{user}}:{{pass}}@{ip}:554/Streaming/Channels/101',
            'Dahua': f'rtsp://{{user}}:{{pass}}@{ip}:554/cam/realmonitor?channel=1&subtype=0',
            'TP-Link Tapo': f'rtsp://{{user}}:{{pass}}@{ip}:554/stream1',
            'Reolink': f'rtsp://{{user}}:{{pass}}@{ip}:554/h264Preview_01_main',
            'Amcrest': f'rtsp://{{user}}:{{pass}}@{ip}:554/cam/realmonitor?channel=1&subtype=0',
        }
        return templates.get(manufacturer, f'rtsp://{{user}}:{{pass}}@{ip}:554/stream1')
