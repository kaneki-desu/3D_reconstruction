import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

import numpy as np
import os


# ============================================================
# CONFIGURATION
# ============================================================

SCANS = [
    ("scan_0deg_raw.ply", 0, [1.0, 0.15, 0.15]),
    ("scan_120deg_raw.ply", 120, [0.15, 1.0, 0.15]),
    ("scan_240deg_raw.ply", 240, [0.15, 0.35, 1.0]),
]

OUTPUT_FILE = "merged_aligned_translated.ply"

PREVIEW_VOXEL_SIZE = 1.0

INITIAL_AXIS_X = 0.0
INITIAL_AXIS_Z = 510.0
INITIAL_ROTATION_Y_DEG = 0.0

PANEL_WIDTH = 410

TRANSLATION_LIMIT = 200.0


# ============================================================
# TERMINAL LOGGING
# ============================================================

def log(message):
    print(f"\033[96m[SCANNER]\033[0m {message}")


def success(message):
    print(f"\033[92m[  OK  ]\033[0m {message}")


def warning(message):
    print(f"\033[93m[ WARN ]\033[0m {message}")


# ============================================================
# LOAD POINT CLOUDS
# ============================================================

original_clouds = []

log("Initializing reconstruction viewer...")

for filename, angle, color in SCANS:

    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Missing input point cloud: {filename}"
        )

    cloud = o3d.io.read_point_cloud(filename)

    if len(cloud.points) == 0:
        raise ValueError(f"Empty point cloud: {filename}")

    points = np.asarray(cloud.points).copy()

    original_clouds.append({
        "filename": filename,
        "angle": angle,
        "color": color,
        "points": points
    })

    success(
        f"Loaded {filename}: {len(points):,} points"
    )


all_original_points = np.vstack([
    scan["points"] for scan in original_clouds
])

all_original_points = all_original_points[
    np.isfinite(all_original_points).all(axis=1)
]

if len(all_original_points) == 0:
    raise ValueError("No valid points found in input clouds.")

axis_names = ["X", "Y", "Z"]

axis_min = np.min(all_original_points, axis=0)
axis_max = np.max(all_original_points, axis=0)

for i in range(3):
    if axis_max[i] <= axis_min[i]:
        axis_min[i] -= 1
        axis_max[i] += 1


# ============================================================
# FILTER CONFIGURATION
# ============================================================

filter_settings = {
    "X": {
        "enabled": False,
        "remove_above": True,
        "threshold": float((axis_min[0] + axis_max[0]) / 2)
    },

    "Y": {
        "enabled": False,
        "remove_above": True,
        "threshold": float((axis_min[1] + axis_max[1]) / 2)
    },

    "Z": {
        "enabled": True,
        "remove_above": True,
        "threshold": 750.0
    }
}


# ============================================================
# GEOMETRY FUNCTIONS
# ============================================================

def rotate_y_around_pivot(points, angle_deg, axis_x, axis_z):
    """
    Rotate points by `angle_deg` around a Y-axis passing through (axis_x, 0, axis_z).
    """
    if len(points) == 0 or angle_deg == 0.0:
        return points.copy()

    rad = np.radians(angle_deg)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)

    rotation = np.array([
        [cos_a, 0.0, sin_a],
        [0.0,   1.0, 0.0],
        [-sin_a, 0.0, cos_a]
    ], dtype=np.float64)

    pivot = np.array([axis_x, 0.0, axis_z], dtype=np.float64)

    return (points - pivot) @ rotation.T + pivot


def get_aligned_points(scan_index):
    """
    Filter original points, apply scan inverse rotation + global Y rotation,
    then translate.
    """
    scan = original_clouds[scan_index]
    points = scan["points"]

    # Step 1: Filter in the original scan coordinates.
    mask = np.isfinite(points).all(axis=1)
    for axis_index, axis in enumerate(axis_names):
        settings = filter_settings[axis]
        if not settings["enabled"]:
            continue
        threshold = settings["threshold"]
        if settings["remove_above"]:
            mask &= points[:, axis_index] <= threshold
        else:
            mask &= points[:, axis_index] >= threshold
    points = points[mask]

    # Step 2: Align around the selected scan rotation axis, then apply global Y rotation.
    points = rotate_y_around_pivot(
        points,
        -scan["angle"],
        axis_x,
        axis_z
    )
    points = rotate_y_around_pivot(
        points,
        rotation_y_deg,
        axis_x,
        axis_z
    )

    # Step 3: Apply global translation.
    points = points + np.array([
        translation_x,
        translation_y,
        translation_z
    ])

    return points


def get_preview_cloud(points, color):
    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(points)

    cloud.paint_uniform_color(color)

    if len(points) > 0 and PREVIEW_VOXEL_SIZE > 0:
        cloud = cloud.voxel_down_sample(
            PREVIEW_VOXEL_SIZE
        )

    return cloud


# ============================================================
# APPLICATION STATE
# ============================================================

axis_x = INITIAL_AXIS_X
axis_z = INITIAL_AXIS_Z
rotation_y_deg = INITIAL_ROTATION_Y_DEG

translation_x = 0.0
translation_y = 0.0
translation_z = 0.0

point_size = 2.0

visibility = [True, True, True]


# ============================================================
# NUMBER STEPPER WIDGET (SLIDER + TYPED INPUT + UP/DOWN BUTTONS)
# ============================================================

class NumberStepper:
    """
    Combines a slider, a direct numeric text box, an OK commit button,
    and ▲ / ▼ step buttons.
    """

    def __init__(
        self,
        parent,
        label,
        minimum,
        maximum,
        initial,
        step,
        callback,
        unit="",
        decimals=2,
        clamp_to_limits=False,
    ):
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.step = float(step)
        self.callback = callback
        self.unit = unit
        self.decimals = int(decimals)
        self.clamp_to_limits = bool(clamp_to_limits)
        self._syncing = False

        header = gui.Horiz(4)
        header.add_child(gui.Label(label))
        self.value_label = gui.Label("")
        header.add_child(self.value_label)
        parent.add_child(header)

        control_row = gui.Horiz(4)

        self.text_edit = gui.TextEdit()
        self.text_edit.set_on_value_changed(self._on_text_changed_live)
        control_row.add_child(self.text_edit)

        btn_apply = gui.Button("OK")
        btn_apply.set_on_clicked(self._on_apply_clicked)
        control_row.add_child(btn_apply)

        btn_down = gui.Button("▼")
        btn_down.set_on_clicked(self._on_decrement)
        control_row.add_child(btn_down)

        btn_up = gui.Button("▲")
        btn_up.set_on_clicked(self._on_increment)
        control_row.add_child(btn_up)

        parent.add_child(control_row)

        self.slider = gui.Slider(gui.Slider.DOUBLE)
        self.slider.set_limits(self.minimum, self.maximum)
        self.slider.set_on_value_changed(self._on_slider_changed)
        parent.add_child(self.slider)

        self.set_value(initial, notify=False, update_text=True)

    def _format_num(self, val):
        return f"{val:.{self.decimals}f}"

    def _format_display(self, val):
        suffix = f" {self.unit}" if self.unit else ""
        return f"({self._format_num(val)}{suffix})"

    def _apply_bounds(self, val):
        if self.clamp_to_limits:
            return float(np.clip(val, self.minimum, self.maximum))
        return float(val)

    def set_value(self, value, notify=True, update_text=True):
        if self._syncing:
            return
        self._syncing = True
        try:
            val = self._apply_bounds(value)
            self.slider.double_value = float(
                np.clip(val, self.minimum, self.maximum)
            )
            if update_text:
                self.text_edit.text_value = self._format_num(val)
            self.value_label.text = self._format_display(val)
        finally:
            self._syncing = False

        if notify and self.callback is not None:
            self.callback(val)

    def _on_slider_changed(self, value):
        if self._syncing:
            return
        self.set_value(float(value), notify=True, update_text=True)

    def _parse_text(self, text):
        cleaned = text.strip()
        if not cleaned or cleaned in ("-", "+", ".", "-.", "+."):
            return None
        try:
            val = float(cleaned)
        except ValueError:
            return None
        if not np.isfinite(val):
            return None
        return val

    def _on_apply_clicked(self):
        if self._syncing:
            return
        val = self._parse_text(self.text_edit.text_value)
        if val is None:
            self.text_edit.text_value = self._format_num(self.slider.double_value)
            return
        self.set_value(val, notify=True, update_text=True)

    def _on_text_changed_live(self, text):
        if self._syncing:
            return
        val = self._parse_text(text)
        if val is None:
            return
        self.set_value(val, notify=True, update_text=False)

    def _on_increment(self):
        current = self._parse_text(self.text_edit.text_value)
        if current is None:
            current = self.slider.double_value
        self.set_value(current + self.step, notify=True, update_text=True)

    def _on_decrement(self):
        current = self._parse_text(self.text_edit.text_value)
        if current is None:
            current = self.slider.double_value
        self.set_value(current - self.step, notify=True, update_text=True)


# ============================================================
# OPEN3D GUI
# ============================================================

class AlignmentViewer:

    def __init__(self):

        self.app = gui.Application.instance

        self.window = self.app.create_window(
            "3D Scanner | Live Alignment & Filtering",
            1500,
            900
        )

        self.widget = gui.SceneWidget()

        self.widget.scene = rendering.Open3DScene(
            self.window.renderer
        )

        self.widget.scene.set_background(
            [0.055, 0.065, 0.085, 1.0]
        )

        self.widget.scene.show_axes(True)

        self.material = rendering.MaterialRecord()
        self.material.shader = "defaultUnlit"
        self.material.point_size = point_size

        self.panel = gui.ScrollableVert(
            0,
            gui.Margins(12, 12, 12, 12)
        )

        self.panel_width = PANEL_WIDTH

        self.geometry_names = []

        self._build_ui()

        self.window.add_child(self.widget)
        self.window.add_child(self.panel)

        self.window.set_on_layout(self._on_layout)

        self.update_scene()

        self.set_camera("front")

    # ========================================================
    # UI HELPERS
    # ========================================================

    def add_heading(self, text):
        self.panel.add_child(gui.Label(text))

    def add_separator(self):
        self.panel.add_child(
            gui.Label("--------------------------------")
        )

    def add_stepper(
        self,
        parent,
        label,
        minimum,
        maximum,
        initial,
        step,
        callback,
        unit="",
        decimals=2,
        clamp_to_limits=False,
    ):
        return NumberStepper(
            parent=parent,
            label=label,
            minimum=minimum,
            maximum=maximum,
            initial=initial,
            step=step,
            callback=callback,
            unit=unit,
            decimals=decimals,
            clamp_to_limits=clamp_to_limits,
        )

    def add_button(self, parent, text, callback):
        button = gui.Button(text)
        button.set_on_clicked(callback)
        parent.add_child(button)
        return button

    # ========================================================
    # BUILD UI
    # ========================================================

    def _build_ui(self):

        # ----------------------------------------------------
        # FILTERING
        # ----------------------------------------------------

        self.add_heading("POINT CLOUD FILTERING")

        self.panel.add_child(
            gui.Label(
                "Filters apply to all scans BEFORE rotation."
            )
        )

        self.filter_controls = {}

        for axis_index, axis in enumerate(axis_names):

            settings = filter_settings[axis]

            self.panel.add_child(
                gui.Label(f"--- {axis}-AXIS FILTER ---")
            )

            enable = gui.Checkbox("Enable filter")
            enable.checked = settings["enabled"]

            def on_enable(value, a=axis):
                filter_settings[a]["enabled"] = value
                self.update_scene()

            enable.set_on_checked(on_enable)
            self.panel.add_child(enable)

            direction = gui.Checkbox(
                "Remove points ABOVE threshold"
            )
            direction.checked = settings["remove_above"]

            def on_direction(value, a=axis):
                filter_settings[a]["remove_above"] = value
                self.update_scene()

            direction.set_on_checked(on_direction)
            self.panel.add_child(direction)

            if axis in ("X", "Y"):
                slider_min = -300.0
                slider_max = 300.0
                initial = float(np.clip(
                    settings["threshold"],
                    slider_min,
                    slider_max
                ))
                settings["threshold"] = initial
            else:
                slider_min = float(axis_min[axis_index])
                slider_max = float(axis_max[axis_index])
                initial = settings["threshold"]
                slider_min = min(slider_min, initial)
                slider_max = max(slider_max, initial)
                margin = max(
                    (slider_max - slider_min) * 0.02,
                    1.0
                )
                slider_min -= margin
                slider_max += margin

            def on_threshold(value, a=axis):
                filter_settings[a]["threshold"] = float(value)
                self.update_scene()

            stepper = self.add_stepper(
                self.panel,
                f"{axis} Threshold",
                slider_min,
                slider_max,
                initial,
                step=1.0,
                callback=on_threshold,
                unit="mm",
                decimals=2,
                clamp_to_limits=False,
            )

            self.filter_controls[axis] = {
                "enable": enable,
                "direction": direction,
                "stepper": stepper,
            }

        self.add_separator()

        # ----------------------------------------------------
        # ROTATION AXIS & Y-AXIS ROTATION
        # ----------------------------------------------------

        self.add_heading("ROTATION AXIS & Y ROTATION")

        self.axis_x_stepper = self.add_stepper(
            self.panel,
            "Axis X",
            -200.0,
            200.0,
            axis_x,
            step=1.0,
            callback=self.on_axis_x,
            unit="mm",
            decimals=2,
            clamp_to_limits=False,
        )

        self.axis_z_stepper = self.add_stepper(
            self.panel,
            "Axis Z",
            350.0,
            850.0,
            axis_z,
            step=1.0,
            callback=self.on_axis_z,
            unit="mm",
            decimals=2,
            clamp_to_limits=False,
        )

        self.rotation_y_stepper = self.add_stepper(
            self.panel,
            "Y-Axis Rotation",
            -180.0,
            180.0,
            rotation_y_deg,
            step=1.0,
            callback=self.on_rotation_y,
            unit="deg",
            decimals=2,
            clamp_to_limits=False,
        )

        self.add_button(
            self.panel,
            "Reset Y Rotation (0 deg)",
            self.reset_rotation_y
        )

        self.add_separator()

        # ----------------------------------------------------
        # SCAN VISIBILITY
        # ----------------------------------------------------

        self.add_heading("SCAN VISIBILITY")

        self.visibility_controls = []

        for i, scan in enumerate(original_clouds):

            checkbox = gui.Checkbox(
                scan["filename"]
            )
            checkbox.checked = True

            def on_visibility(value, index=i):
                visibility[index] = value
                self.update_scene()

            checkbox.set_on_checked(on_visibility)
            self.panel.add_child(checkbox)
            self.visibility_controls.append(checkbox)

        self.add_separator()

        # ----------------------------------------------------
        # POINT SIZE
        # ----------------------------------------------------

        self.add_heading("DISPLAY")

        self.point_size_stepper = self.add_stepper(
            self.panel,
            "Point Size",
            1.0,
            8.0,
            point_size,
            step=0.5,
            callback=self.on_point_size,
            unit="px",
            decimals=1,
            clamp_to_limits=True,
        )

        self.add_separator()

        # ----------------------------------------------------
        # CAMERA PRESETS
        # ----------------------------------------------------

        self.add_heading("CAMERA PRESETS")

        self.add_button(
            self.panel,
            "Front View",
            lambda: self.set_camera("front")
        )

        self.add_button(
            self.panel,
            "Top View",
            lambda: self.set_camera("top")
        )

        self.add_button(
            self.panel,
            "Side View",
            lambda: self.set_camera("side")
        )

        self.add_button(
            self.panel,
            "Reset Camera",
            lambda: self.set_camera("front")
        )

        self.add_separator()

        # ----------------------------------------------------
        # ADVANCED TRANSLATION - COLLAPSED
        # ----------------------------------------------------

        translation_section = gui.CollapsableVert(
            "Advanced Translation",
            0,
            gui.Margins(4, 4, 4, 4)
        )

        translation_section.set_is_open(False)

        self.translation_x_stepper = self.add_stepper(
            translation_section,
            "Translate X",
            -TRANSLATION_LIMIT,
            TRANSLATION_LIMIT,
            0.0,
            step=1.0,
            callback=self.on_translation_x,
            unit="mm",
            decimals=2,
            clamp_to_limits=False,
        )

        self.translation_y_stepper = self.add_stepper(
            translation_section,
            "Translate Y",
            -TRANSLATION_LIMIT,
            TRANSLATION_LIMIT,
            0.0,
            step=1.0,
            callback=self.on_translation_y,
            unit="mm",
            decimals=2,
            clamp_to_limits=False,
        )

        self.translation_z_stepper = self.add_stepper(
            translation_section,
            "Translate Z",
            -TRANSLATION_LIMIT,
            TRANSLATION_LIMIT,
            0.0,
            step=1.0,
            callback=self.on_translation_z,
            unit="mm",
            decimals=2,
            clamp_to_limits=False,
        )

        self.add_button(
            translation_section,
            "Reset Translation",
            self.reset_translation
        )

        self.panel.add_child(translation_section)

        self.add_separator()

        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        self.add_button(
            self.panel,
            "SAVE MERGED POINT CLOUD",
            self.save_merged
        )

    # ========================================================
    # WINDOW LAYOUT
    # ========================================================

    def _on_layout(self, layout_context):

        rect = self.window.content_rect

        self.panel.frame = gui.Rect(
            rect.x,
            rect.y,
            self.panel_width,
            rect.height
        )

        self.widget.frame = gui.Rect(
            rect.x + self.panel_width,
            rect.y,
            rect.width - self.panel_width,
            rect.height
        )

    # ========================================================
    # CONTROL CALLBACKS
    # ========================================================

    def on_axis_x(self, value):
        global axis_x
        axis_x = float(value)
        self.update_scene()

    def on_axis_z(self, value):
        global axis_z
        axis_z = float(value)
        self.update_scene()

    def on_rotation_y(self, value):
        global rotation_y_deg
        rotation_y_deg = float(value)
        self.update_scene()

    def reset_rotation_y(self):
        global rotation_y_deg
        rotation_y_deg = 0.0
        self.rotation_y_stepper.set_value(0.0, notify=False, update_text=True)
        self.update_scene()

    def on_point_size(self, value):
        global point_size
        point_size = float(value)
        self.material.point_size = point_size
        self.update_scene()

    def on_translation_x(self, value):
        global translation_x
        translation_x = float(value)
        self.update_scene()

    def on_translation_y(self, value):
        global translation_y
        translation_y = float(value)
        self.update_scene()

    def on_translation_z(self, value):
        global translation_z
        translation_z = float(value)
        self.update_scene()

    def reset_translation(self):
        global translation_x, translation_y, translation_z
        translation_x = 0.0
        translation_y = 0.0
        translation_z = 0.0

        self.translation_x_stepper.set_value(0.0, notify=False, update_text=True)
        self.translation_y_stepper.set_value(0.0, notify=False, update_text=True)
        self.translation_z_stepper.set_value(0.0, notify=False, update_text=True)

        self.update_scene()

    # ========================================================
    # LIVE SCENE UPDATE
    # ========================================================

    def update_scene(self):

        log("Updating live reconstruction...")

        for name in self.geometry_names:
            try:
                self.widget.scene.remove_geometry(name)
            except Exception:
                pass

        self.geometry_names.clear()

        total_points = 0

        for i, scan in enumerate(original_clouds):

            if not visibility[i]:
                continue

            points = get_aligned_points(i)
            total_points += len(points)

            if len(points) == 0:
                continue

            preview = get_preview_cloud(
                points,
                scan["color"]
            )

            name = f"scan_{i}"

            self.widget.scene.add_geometry(
                name,
                preview,
                self.material
            )

            self.geometry_names.append(name)

            log(
                f"{scan['filename']} -> "
                f"{len(points):,} filtered points"
            )

        success(
            f"Live preview updated | "
            f"{total_points:,} points before preview downsampling"
        )

    # ========================================================
    # CAMERA
    # ========================================================

    def set_camera(self, preset):

        visible_points = []

        for i in range(len(original_clouds)):
            if not visibility[i]:
                continue
            points = get_aligned_points(i)
            if len(points) > 0:
                visible_points.append(points)

        if not visible_points:
            return

        points = np.vstack(visible_points)

        minimum = np.min(points, axis=0)
        maximum = np.max(points, axis=0)

        center = (minimum + maximum) / 2
        extent = np.max(maximum - minimum)

        if not np.isfinite(extent) or extent < 1:
            extent = 100.0

        distance = extent * 1.8

        bbox = o3d.geometry.AxisAlignedBoundingBox(
            minimum,
            maximum
        )

        self.widget.setup_camera(
            60,
            bbox,
            center
        )

        if preset == "front":
            eye = center + np.array([0, -distance, 0])
            up = [0, 0, 1]
        elif preset == "top":
            eye = center + np.array([0, 0, distance])
            up = [0, 1, 0]
        elif preset == "side":
            eye = center + np.array([distance, 0, 0])
            up = [0, 0, 1]
        else:
            return

        self.widget.look_at(
            center,
            eye,
            up
        )

    # ========================================================
    # FULL RESOLUTION EXPORT
    # ========================================================

    def save_merged(self):

        log("Starting full-resolution export...")

        merged = o3d.geometry.PointCloud()
        total_points = 0

        for i, scan in enumerate(original_clouds):

            log(f"Processing {scan['filename']}...")

            points = get_aligned_points(i)

            if len(points) == 0:
                warning(f"No points remaining in {scan['filename']}")
                continue

            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(points)
            cloud.paint_uniform_color(scan["color"])

            merged += cloud
            total_points += len(points)

            success(f"Processed {len(points):,} points")

        if len(merged.points) == 0:
            warning("Nothing to save.")
            return

        log("Writing full-resolution PLY...")

        result = o3d.io.write_point_cloud(
            OUTPUT_FILE,
            merged,
            write_ascii=False,
            compressed=False
        )

        if result:
            success(f"Saved {OUTPUT_FILE}")
            success(f"Total exported points: {total_points:,}")
        else:
            warning("Failed to write output file.")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    log("Launching Open3D interface...")

    app = gui.Application.instance
    app.initialize()

    viewer = AlignmentViewer()

    app.run()