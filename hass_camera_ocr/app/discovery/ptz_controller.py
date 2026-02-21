"""ONVIF PTZ control for cameras."""

import time
from urllib.parse import urlparse

from config import logger


class PTZController:
    """ONVIF PTZ control for cameras."""

    # PTZ SOAP templates
    PTZ_CONTINUOUS_MOVE = '''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
    <s:Body>
        <ContinuousMove xmlns="http://www.onvif.org/ver20/ptz/wsdl">
            <ProfileToken>{profile}</ProfileToken>
            <Velocity>
                <PanTilt xmlns="http://www.onvif.org/ver10/schema" x="{pan}" y="{tilt}"/>
            </Velocity>
        </ContinuousMove>
    </s:Body>
</s:Envelope>'''

    PTZ_STOP = '''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
    <s:Body>
        <Stop xmlns="http://www.onvif.org/ver20/ptz/wsdl">
            <ProfileToken>{profile}</ProfileToken>
            <PanTilt>true</PanTilt>
            <Zoom>true</Zoom>
        </Stop>
    </s:Body>
</s:Envelope>'''

    PTZ_GOTO_HOME = '''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
    <s:Body>
        <GotoHomePosition xmlns="http://www.onvif.org/ver20/ptz/wsdl">
            <ProfileToken>{profile}</ProfileToken>
        </GotoHomePosition>
    </s:Body>
</s:Envelope>'''

    # Common profile token names used by different camera manufacturers
    PROFILE_TOKENS = ['Profile_1', 'profile_1', 'MainStream', 'Profile1', '000', '001', 'token']

    # Common ONVIF HTTP ports to try
    ONVIF_PORTS = [80, 8080, 8000, 8899, 2020, 8081, 8088]

    @classmethod
    def move(cls, camera_config, direction: str, speed: float = 0.5, duration: float = 0.3) -> dict:
        """Send PTZ command to camera."""
        try:
            # Parse stream URL to get camera IP and credentials
            parsed = urlparse(camera_config.stream_url)
            host = parsed.hostname
            username = camera_config.username or parsed.username or ''
            password = camera_config.password or parsed.password or ''

            if not host:
                return {'error': 'Could not determine camera IP from stream URL'}

            # Build comprehensive list of ONVIF PTZ URLs to try
            ptz_urls = []
            for port in cls.ONVIF_PORTS:
                ptz_urls.append(f"http://{host}:{port}/onvif/PTZ")
                ptz_urls.append(f"http://{host}:{port}/onvif/ptz_service")
                ptz_urls.append(f"http://{host}:{port}/onvif/PTZ_service")
                ptz_urls.append(f"http://{host}:{port}/onvif/device_service")
            ptz_urls.append(f"http://{host}/onvif/PTZ")
            ptz_urls.append(f"http://{host}/onvif/ptz_service")

            logger.debug(f"PTZ: Will try {len(ptz_urls)} URLs for host {host}")

            # Determine pan/tilt values based on direction
            pan = 0.0
            tilt = 0.0
            if direction == 'left':
                pan = -speed
            elif direction == 'right':
                pan = speed
            elif direction == 'up':
                tilt = speed
            elif direction == 'down':
                tilt = -speed
            elif direction == 'home':
                for ptz_url in ptz_urls:
                    for profile in cls.PROFILE_TOKENS:
                        result = cls._goto_home(ptz_url, username, password, profile)
                        if result.get('success'):
                            return result
                return {'error': 'PTZ home command failed on all endpoints'}

            # Try different URLs and profiles
            last_error = None
            for ptz_url in ptz_urls:
                for profile in cls.PROFILE_TOKENS:
                    logger.debug(f"Trying PTZ: URL={ptz_url}, profile={profile}")
                    move_result = cls._send_ptz_command(
                        ptz_url, username, password,
                        cls.PTZ_CONTINUOUS_MOVE.format(profile=profile, pan=pan, tilt=tilt)
                    )

                    if move_result.get('success'):
                        # Wait for movement
                        time.sleep(duration)

                        # Stop movement
                        cls._send_ptz_command(
                            ptz_url, username, password,
                            cls.PTZ_STOP.format(profile=profile)
                        )

                        logger.info(f"PTZ success: URL={ptz_url}, profile={profile}")
                        return {'success': True, 'direction': direction}

                    last_error = move_result.get('error')
                    # Don't try more profiles if it's a connection error
                    if 'Connection failed' in str(last_error):
                        break

            return {'error': f'PTZ command failed: {last_error}'}

        except Exception as e:
            logger.error(f"PTZ error: {e}")
            return {'error': str(e)}

    @classmethod
    def _goto_home(cls, ptz_url: str, username: str, password: str, profile: str = 'Profile_1') -> dict:
        """Go to home position."""
        return cls._send_ptz_command(
            ptz_url, username, password,
            cls.PTZ_GOTO_HOME.format(profile=profile)
        )

    @classmethod
    def _send_ptz_command(cls, url: str, username: str, password: str, soap_body: str) -> dict:
        """Send ONVIF PTZ SOAP command."""
        import urllib.request
        import urllib.error

        try:
            headers = {
                'Content-Type': 'application/soap+xml; charset=utf-8',
            }

            req = urllib.request.Request(url, data=soap_body.encode('utf-8'), headers=headers, method='POST')

            # Add basic auth if credentials provided
            if username and password:
                import base64
                credentials = base64.b64encode(f"{username}:{password}".encode()).decode()
                req.add_header('Authorization', f'Basic {credentials}')

            with urllib.request.urlopen(req, timeout=5) as response:
                response.read()
                return {'success': True}

        except urllib.error.HTTPError as e:
            logger.warning(f"PTZ HTTP error: {e.code} - {e.reason}")
            if e.code == 401:
                return {'error': 'Authentication failed. Check camera credentials.'}
            return {'error': f'HTTP {e.code}: {e.reason}'}
        except urllib.error.URLError as e:
            logger.warning(f"PTZ URL error: {e.reason}")
            return {'error': f'Connection failed: {e.reason}'}
        except Exception as e:
            logger.error(f"PTZ command error: {e}")
            return {'error': str(e)}
