"""Camera discovery routes."""

from flask import jsonify

from config import logger
from discovery.onvif_discovery import ONVIFDiscovery
from discovery.port_scanner import PortScanner


def register_discovery_routes(app, processor):

    @app.route('/api/discover', methods=['POST'])
    def discover_cameras():
        """Discover cameras on the network using ONVIF, direct probing, and port scanning."""
        cameras = []
        seen_ips = set()

        # Try ONVIF WS-Discovery first
        logger.info("Starting ONVIF WS-Discovery...")
        onvif_cameras = ONVIFDiscovery.discover(timeout=5.0)
        for cam in onvif_cameras:
            if cam['ip'] not in seen_ips:
                cameras.append(cam)
                seen_ips.add(cam['ip'])
        logger.info(f"WS-Discovery found {len(onvif_cameras)} cameras")

        # Also try port scanning to find potential cameras
        logger.info("Starting port scan discovery...")
        port_cameras = PortScanner.scan_network(timeout=0.3)

        # Collect IPs that have camera-like ports open but weren't found by WS-Discovery
        ips_to_probe = []
        for cam in port_cameras:
            if cam['ip'] not in seen_ips:
                ips_to_probe.append(cam['ip'])
                # Add port-scanned cameras to the list
                cameras.append(cam)
                seen_ips.add(cam['ip'])

        # Try direct ONVIF probe on IPs found by port scanning
        if ips_to_probe:
            logger.info(f"Probing {len(ips_to_probe)} IPs for ONVIF devices...")
            direct_cameras = ONVIFDiscovery.probe_direct(ips_to_probe, timeout=2.0)

            # Update existing entries with ONVIF info if found
            for direct_cam in direct_cameras:
                # Find and update the existing entry
                for i, cam in enumerate(cameras):
                    if cam['ip'] == direct_cam['ip']:
                        cameras[i] = direct_cam  # Replace with more detailed info
                        break

        logger.info(f"Total cameras discovered: {len(cameras)}")
        return jsonify(cameras)
