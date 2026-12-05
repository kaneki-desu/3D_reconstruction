
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import numpy as np
import copy
import os


# ============================================================
# CONFIGURATION
# ============================================================

SCANS = [
    ("scan_0deg_raw.ply", 0,   [1.0, 0.2, 0.2]),
    ("scan_120deg_raw.ply", 120, [0.2, 1.0, 0.2]),
    ("scan_240deg_raw.ply", 240, [0.2, 0.4, 1.0]),
]

OUTPUT_FILE = "merged_aligned_translated.ply"

PREVIEW_VOXEL_SIZE = 1.0
POINT_SIZE = 2.0

INITIAL_AXIS_X = 0.0
INITIAL_AXIS_Z = 510.0

TRANSLATION_LIMIT = 200.0


# ============================================================
# LOAD FULL-RESOLUTION CLOUDS
# ============================================================

original_clouds = []

for filename, angle, color in SCANS:
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Missing file: {filename}")

    cloud = o3d.io.read_point_cloud(filename)

    if cloud.is_empty():
        raise ValueError(f"Point cloud is empty: {filename}")

    print(f"Loaded {filename}: {len(cloud.points)} points")
    original_clouds.append((cloud, angle, color))


# ============================================================
# ROTATION
# Rotate around Y axis passing through (axis_x, 0, axis_z)
# ============================================================

def inverse_rotate(points, angle_deg, axis_x, axis_z):

    angle = np.radians(-angle_deg)

    c = np.cos(angle)
    s = np.sin(angle)

    rotation_matrix = np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ])

    pivot = np.array([axis_x, 0.0, axis_z])

    return (points - pivot) @ rotation_matrix.T + pivot


# ============================================================
# APPLICATION
# ============================================================

class AlignmentViewer:

    def __init__(self):

        self.app = gui.Application.instance
        self.app.initialize()

        self.window = self.app.create_window(
            "3D Scanner - Alignment Viewer",
            1500,
            900
        )

        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(
            self.window.renderer
        )

        self.scene_widget.scene.set_background(
            [0.08, 0.08, 0.10, 1.0]
        )

        self.window.add_child(self.scene_widget)

        self.panel = gui.Vert(10, gui.Margins(12, 12, 12, 12))
        self.panel.preferred_width = 300

        self.window.add_child(self.panel)

        self.axis_x = INITIAL_AXIS_X
        self.axis_z = INITIAL_AXIS_Z

        self.translate_x = 0.0
        self.translate_y = 0.0
        self.translate_z = 0.0

        self.point_size = POINT_SIZE

        self.scan_visible = [True] * len(original_clouds)

        self.preview_clouds = []
        self.geometry_names = []

        self.camera_initialized = False

        self._create_preview_clouds()
        self._build_controls()

        self.window.set_on_layout(self._on_layout)

        self.update_clouds()
        self.window.set_on_close(self._on_close)

    # --------------------------------------------------------
    # PREVIEW CLOUDS
    # --------------------------------------------------------

    def _create_preview_clouds(self):

        for cloud, angle, color in original_clouds:

            preview = cloud.voxel_down_sample(
                PREVIEW_VOXEL_SIZE
            )

            preview.paint_uniform_color(color)

            self.preview_clouds.append(preview)

        self.coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=50.0,
            origin=[0, 0, 0]
        )

    # --------------------------------------------------------
    # UI HELPERS
    # --------------------------------------------------------

    def add_section(self, title):

        label = gui.Label(title)
        self.panel.add_child(label)

    def add_slider(
        self,
        title,
        minimum,
        maximum,
        initial,
        callback,
        is_int=False
    ):

        self.panel.add_child(gui.Label(title))

        slider_type = (
            gui.Slider.INT
            if is_int
            else gui.Slider.DOUBLE
        )

        slider = gui.Slider(slider_type)
        slider.set_limits(minimum, maximum)
        slider.double_value = initial

        slider.set_on_value_changed(callback)

        self.panel.add_child(slider)

        return slider

    # --------------------------------------------------------
    # BUILD UI
    # --------------------------------------------------------

    def _build_controls(self):

        self.panel.add_child(
            gui.Label("3D SCANNER CONTROLS")
        )

        self.panel.add_child(gui.Label(
            "Adjust rotation axis and translation"
        ))

        # --------------------------------------------
        # ROTATION AXIS
        # --------------------------------------------

        self.add_section("ROTATION AXIS")

        self.axis_x_slider = self.add_slider(
            "Axis X",
            -200,
            200,
            self.axis_x,
            self.on_axis_x_changed
        )

        self.axis_z_slider = self.add_slider(
            "Axis Z",
            350,
            850,
            self.axis_z,
            self.on_axis_z_changed
        )

        # --------------------------------------------
        # TRANSLATION
        # --------------------------------------------

        self.add_section("TRANSLATION")

        self.tx_slider = self.add_slider(
            "Translate X (mm)",
            -TRANSLATION_LIMIT,
            TRANSLATION_LIMIT,
            0,
            self.on_tx_changed
        )

        self.ty_slider = self.add_slider(
            "Translate Y (mm)",
            -TRANSLATION_LIMIT,
            TRANSLATION_LIMIT,
            0,
            self.on_ty_changed
        )

        self.tz_slider = self.add_slider(
            "Translate Z (mm)",
            -TRANSLATION_LIMIT,
            TRANSLATION_LIMIT,
            0,
            self.on_tz_changed
        )

        reset_translation = gui.Button(
            "Reset Translation"
        )
        reset_translation.set_on_clicked(
            self.reset_translation
        )
        self.panel.add_child(reset_translation)

        # --------------------------------------------
        # DISPLAY
        # --------------------------------------------

        self.add_section("DISPLAY")

        self.point_slider = self.add_slider(
            "Point Size",
            1,
            8,
            POINT_SIZE,
            self.on_point_size_changed
        )

        self.add_section("SCAN VISIBILITY")

        self.scan_checks = []

        for i, (_, angle, _) in enumerate(original_clouds):

            checkbox = gui.Checkbox(
                f"Scan {angle} degrees"
            )

            checkbox.checked = True

            checkbox.set_on_checked(
                lambda checked, index=i:
                    self.on_visibility_changed(index, checked)
            )

            self.panel.add_child(checkbox)
            self.scan_checks.append(checkbox)

        # --------------------------------------------
        # CAMERA
        # --------------------------------------------

        self.add_section("CAMERA")

        for label, direction in [
            ("Top View", "top"),
            ("Front View", "front"),
            ("Side View", "side"),
            ("Reset Camera", "reset")
        ]:

            button = gui.Button(label)

            button.set_on_clicked(
                lambda d=direction: self.set_camera_view(d)
            )

            self.panel.add_child(button)

        # --------------------------------------------
        # SAVE
        # --------------------------------------------

        self.panel.add_child(gui.Label(" "))

        save_button = gui.Button(
            "SAVE ALIGNED POINT CLOUD"
        )

        save_button.set_on_clicked(
            self.save_aligned_cloud
        )

        self.panel.add_child(save_button)

    # --------------------------------------------------------
    # SLIDER CALLBACKS
    # --------------------------------------------------------

    def on_axis_x_changed(self, value):

        self.axis_x = value
        self.update_clouds()

    def on_axis_z_changed(self, value):

        self.axis_z = value
        self.update_clouds()

    def on_tx_changed(self, value):

        self.translate_x = value
        self.update_clouds()

    def on_ty_changed(self, value):

        self.translate_y = value
        self.update_clouds()

    def on_tz_changed(self, value):

        self.translate_z = value
        self.update_clouds()

    def on_point_size_changed(self, value):

        self.point_size = value

        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = self.point_size

        for name in self.geometry_names:

            self.scene_widget.scene.modify_geometry_material(
                name,
                material
            )

    def on_visibility_changed(self, index, checked):

        self.scan_visible[index] = checked
        self.update_clouds()

    # --------------------------------------------------------
    # RESET TRANSLATION
    # --------------------------------------------------------

    def reset_translation(self):

        self.translate_x = 0.0
        self.translate_y = 0.0
        self.translate_z = 0.0

        self.tx_slider.double_value = 0.0
        self.ty_slider.double_value = 0.0
        self.tz_slider.double_value = 0.0

        self.update_clouds()

    # --------------------------------------------------------
    # ALIGN POINTS
    # --------------------------------------------------------

    def get_aligned_points(self, cloud, angle):

        points = np.asarray(cloud.points)

        aligned = inverse_rotate(
            points,
            angle,
            self.axis_x,
            self.axis_z
        )

        translation = np.array([
            self.translate_x,
            self.translate_y,
            self.translate_z
        ])

        return aligned + translation

    # --------------------------------------------------------
    # UPDATE VIEW
    # --------------------------------------------------------

    def update_clouds(self):

        scene = self.scene_widget.scene

        # Remove old geometries
        for name in self.geometry_names:

            if scene.has_geometry(name):
                scene.remove_geometry(name)

        self.geometry_names = []

        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = self.point_size

        visible_points = []

        for i, ((cloud, angle, color), preview) in enumerate(
            zip(original_clouds, self.preview_clouds)
        ):

            if not self.scan_visible[i]:
                continue

            points = self.get_aligned_points(
                preview,
                angle
            )

            display_cloud = o3d.geometry.PointCloud()
            display_cloud.points = o3d.utility.Vector3dVector(
                points
            )

            display_cloud.paint_uniform_color(color)

            name = f"scan_{i}"

            scene.add_geometry(
                name,
                display_cloud,
                material
            )

            self.geometry_names.append(name)

            visible_points.append(points)

        # Coordinate frame remains at world origin
        if scene.has_geometry("coordinate_frame"):
            scene.remove_geometry("coordinate_frame")

        frame_material = rendering.MaterialRecord()
        frame_material.shader = "defaultLit"

        scene.add_geometry(
            "coordinate_frame",
            self.coordinate_frame,
            frame_material
        )

        # Set initial camera only once
        if visible_points and not self.camera_initialized:

            all_points = np.vstack(visible_points)

            lower = np.percentile(all_points, 1, axis=0)
            upper = np.percentile(all_points, 99, axis=0)

            center = (lower + upper) / 2
            extent = np.maximum(upper - lower, 10)

            bbox = o3d.geometry.AxisAlignedBoundingBox(
                center - extent * 0.6,
                center + extent * 0.6
            )

            self.scene_widget.setup_camera(
                60,
                bbox,
                center
            )

            self.camera_initialized = True

    # --------------------------------------------------------
    # CAMERA PRESETS
    # --------------------------------------------------------

    def set_camera_view(self, direction):

        points = []

        for i, ((cloud, angle, color), preview) in enumerate(
            zip(original_clouds, self.preview_clouds)
        ):

            if not self.scan_visible[i]:
                continue

            points.append(
                self.get_aligned_points(preview, angle)
            )

        if not points:
            return

        all_points = np.vstack(points)

        center = np.median(all_points, axis=0)

        lower = np.percentile(all_points, 1, axis=0)
        upper = np.percentile(all_points, 99, axis=0)

        extent = np.maximum(upper - lower, 10)
        distance = max(np.max(extent) * 1.5, 100)

        if direction == "top":
            eye = center + np.array([0, 0, distance])
            up = [0, 1, 0]

        elif direction == "front":
            eye = center + np.array([0, -distance, 0])
            up = [0, 0, 1]

        elif direction == "side":
            eye = center + np.array([distance, 0, 0])
            up = [0, 0, 1]

        else:
            eye = center + np.array([
                distance,
                -distance,
                distance
            ])
            up = [0, 0, 1]

        self.scene_widget.look_at(
            center,
            eye,
            up
        )

    # --------------------------------------------------------
    # SAVE FULL RESOLUTION CLOUD
    # --------------------------------------------------------

    def save_aligned_cloud(self):

        merged = o3d.geometry.PointCloud()

        for cloud, angle, color in original_clouds:

            points = self.get_aligned_points(
                cloud,
                angle
            )

            aligned_cloud = o3d.geometry.PointCloud()

            aligned_cloud.points = o3d.utility.Vector3dVector(
                points
            )

            # Preserve original colors if available
            if cloud.has_colors():
                aligned_cloud.colors = cloud.colors

            else:
                aligned_cloud.paint_uniform_color(color)

            if cloud.has_normals():
                aligned_cloud.normals = cloud.normals

            merged += aligned_cloud

        o3d.io.write_point_cloud(
            OUTPUT_FILE,
            merged
        )

        print("\nSaved:", OUTPUT_FILE)
        print("Total points:", len(merged.points))

    # --------------------------------------------------------
    # LAYOUT
    # --------------------------------------------------------

    def _on_layout(self, layout_context):

        rect = self.window.content_rect

        panel_width = 300

        self.panel.frame = gui.Rect(
            rect.x,
            rect.y,
            panel_width,
            rect.height
        )

        self.scene_widget.frame = gui.Rect(
            rect.x + panel_width,
            rect.y,
            rect.width - panel_width,
            rect.height
        )

    def _on_close(self):

        return True

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    def run(self):

        self.app.run()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    viewer = AlignmentViewer()
    viewer.run()
