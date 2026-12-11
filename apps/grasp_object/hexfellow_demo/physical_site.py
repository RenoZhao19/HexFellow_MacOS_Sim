"""Load measured pickup settings and the team's existing panel connection record."""
from dataclasses import dataclass, fields
from ipaddress import ip_address
import json
from pathlib import Path

from .controller import Config
from .hardware import MaverSettings, PinchWorkspace
from .physical_hand import HandSettings
from .umi_tool import resolve_arm_tool


@dataclass(frozen=True)
class PhysicalSite:
    settings: MaverSettings
    pick: Config
    force_limits: object
    hand: HandSettings
    mapping: Path
    checkpoint: Path
    camera_port: int
    left_url: str
    right_url: str
    theta_url: str
    selected_tool: str = "specified pinch offset"


def local_path(value, base):
    path = Path(value).expanduser()
    return (base / path).resolve()


def panel_files(document, site_dir):
    root = local_path(document["deployment_root"], site_dir)
    panel = json.loads((root / "configs/local/panel.json").read_text())
    return root, panel, local_path(panel["mapping"], root), local_path(document["checkpoint"], root)


def panel_endpoint(panel, role):
    from hexfellow_deploy.robotics.hardware.x7_joint_console import build_scoped_websocket_url

    item = panel["endpoints"][role]
    address = ip_address(item["address"].split("%")[0])
    interface = panel["interface"] if address.version == 6 and address.is_link_local else None
    return build_scoped_websocket_url(str(address), item["port"], interface)


@dataclass(frozen=True)
class PlanningSite:
    settings: PinchWorkspace
    pick: Config
    mapping: Path
    left_url: str
    right_url: str
    theta_url: str
    selected_tool: str = "specified pinch offset"


def _site_tool(doc):
    arm = doc.get("arm", {})
    offset, label = resolve_arm_tool(arm)
    doc["arm"] = {k: v for k, v in arm.items() if k not in ("tool_model", "tool_opening_deg")}
    doc["arm"]["tcp_offset_m"] = offset
    return label


def load_plan_site(path):
    doc = json.loads(path.read_text())
    selected_tool = _site_tool(doc)
    geometry = ("grasp_offset", "pregrasp_offset", "speed_m_s", "lift_height_m", "target_tol_m")
    required = [(section, name) for section, names in (("arm", PinchWorkspace.__dataclass_fields__),
                ("pick", (*geometry, "label"))) for name in names if doc.get(section, {}).get(name) is None]
    if required:
        raise ValueError("Measure the planning settings: " + ", ".join(f"{s}.{k}" for s, k in required))
    workspace = PinchWorkspace(**{k: doc["arm"][k] for k in PinchWorkspace.__dataclass_fields__})
    # The read-only preview can be used before commissioning force and grip control.
    pick = Config(**{k: v for k, v in doc["pick"].items() if v is not None})
    _, panel, mapping, _ = panel_files(doc, path.parent)
    return PlanningSite(workspace, pick, mapping, *(panel_endpoint(panel, role) for role in ("left", "right", "lift")),
                        selected_tool=selected_tool)


def load_site(path):
    from .next_force import ForceLimits

    doc = json.loads(path.read_text())
    selected_tool = _site_tool(doc)
    sections = {
        "arm": [f.name for f in fields(MaverSettings)],
        "umi": [f.name for f in fields(HandSettings)],
        "pick": ["label", "grasp_offset", "pregrasp_offset", "speed_m_s", "lift_height_m",
                 "push_on_n", "push_off_n", "target_tol_m"],
        "force_limits": [f.name for f in fields(ForceLimits)],
        "camera": ["port"],
    }
    missing = [f"{section}.{key}" for section, keys in sections.items() for key in keys
               if doc.get(section, {}).get(key) is None]
    if missing:
        raise ValueError("Missing site settings: " + ", ".join(missing))
    root, panel, mapping, checkpoint = panel_files(doc, path.parent)
    import hexfellow_deploy
    installed = Path(hexfellow_deploy.__file__).resolve()
    if not installed.is_relative_to(root):
        raise ValueError(f"Use the panel checkout's Python in {root}/.venv/bin (loaded {installed})")
    hand = HandSettings(**dict(doc["umi"], state_dir=local_path(doc["umi"]["state_dir"], path.parent)))
    pick = Config(**doc["pick"])
    limits = ForceLimits(**doc["force_limits"])
    if limits.max_force_n <= pick.push_on_n:
        raise ValueError("The NEXT force range must exceed the configured push threshold")
    port = doc["camera"]["port"]
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid local vision service port")

    return PhysicalSite(MaverSettings(**doc["arm"]), pick, limits, hand, mapping, checkpoint,
                        port, panel_endpoint(panel, "left"), panel_endpoint(panel, "right"),
                        panel_endpoint(panel, "lift"), selected_tool=selected_tool)
