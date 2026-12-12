"""Two suites with different dependencies:

* ``tests/addon``       - the add-on (OpenCV, Flask); runs on the add-on's Python (3.11+)
* ``tests/integration`` - the HA custom integration; needs pytest-homeassistant-custom-component

Each suite is skipped when its dependencies are not installed, so ``pytest`` works in either venv.
"""

import importlib.util

collect_ignore = []
if importlib.util.find_spec("pytest_homeassistant_custom_component") is None:
    collect_ignore.append("integration")
if importlib.util.find_spec("cv2") is None or importlib.util.find_spec("flask") is None:
    collect_ignore.append("addon")
