"""InfraSim authoring extension: dock a panel, place load markers, save scenario.

Loaded by `infrasim author`. Uses omni.ui for the panel and omni.usd for picking.
Scenario persistence goes through infrasim.isaac_ext.scenario_io so the GUI and
headless pipeline share one schema.
"""

import json
import os

import omni.ext
import omni.ui as ui
import omni.usd


class InfraSimAuthorExtension(omni.ext.IExt):
    def on_startup(self, ext_id):
        self._loads = []           # list of load dicts
        self._scenario_name = "authored"
        self._out_dir = os.environ.get("INFRASIM_ARTIFACTS", ".")
        self._build_ui()
        self._sub = (
            omni.usd.get_context()
            .get_stage_event_stream()
            .create_subscription_to_pop(self._on_stage_event, name="infrasim.author")
        )

    def _build_ui(self):
        self._window = ui.Window("InfraSim", width=340, height=460)
        with self._window.frame:
            with ui.VStack(spacing=6):
                ui.Label("Scenario Authoring", height=22)
                with ui.HStack(height=24):
                    ui.Label("Name", width=60)
                    self._name_field = ui.StringField()
                    self._name_field.model.set_value(self._scenario_name)
                ui.Separator(height=4)
                ui.Label("Selected element:", height=20)
                self._sel_label = ui.Label("(pick an element)", height=20)
                with ui.HStack(height=26):
                    ui.Label("Force Z (N)", width=90)
                    self._fz = ui.FloatField()
                    self._fz.model.set_value(-392000.0)
                with ui.HStack(height=26):
                    ui.Label("Pos X (m)", width=90)
                    self._px = ui.FloatField()
                ui.Button("Add load on selected", height=30, clicked_fn=self._add_load)
                ui.Separator(height=4)
                self._loads_label = ui.Label("Loads: 0", height=20)
                with ui.HStack(height=32, spacing=6):
                    ui.Button("Save scenario", clicked_fn=self._save)
                    ui.Button("Clear", clicked_fn=self._clear)
                self._status = ui.Label("", height=40, word_wrap=True)

    # ---- picking ----
    def _on_stage_event(self, event):
        if event.type == int(omni.usd.StageEventType.SELECTION_CHANGED):
            sel = omni.usd.get_context().get_selection().get_selected_prim_paths()
            if sel:
                self._sel_path = sel[0]
                guid = self._guid_of(sel[0])
                self._sel_label.text = f"{guid or sel[0]}"

    def _guid_of(self, path):
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
        return prim.GetCustomDataByKey("ifc_guid") if prim else None

    # ---- actions ----
    def _add_load(self):
        path = getattr(self, "_sel_path", None)
        if not path:
            self._status.text = "Select an element first."
            return
        guid = self._guid_of(path)
        self._loads.append({
            "type": "point", "target_guid": guid or path,
            "position_x": float(self._px.model.get_value_as_float()),
            "force_n": [0.0, 0.0, float(self._fz.model.get_value_as_float())],
            "time_fn": "const",
        })
        self._loads_label.text = f"Loads: {len(self._loads)}"
        self._place_marker(path, len(self._loads) - 1)

    def _place_marker(self, path, i):
        """Draw an arrow prim at the element origin as a visual marker."""
        from pxr import Gf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        name = self._name_field.model.get_value_as_string() or "authored"
        mpath = f"/World/Scenarios/{name}/loads/load_{i}"
        cyl = UsdGeom.Cylinder.Define(stage, mpath)
        cyl.CreateRadiusAttr(0.15)
        cyl.CreateHeightAttr(2.0)
        prim = stage.GetPrimAtPath(path)
        bbox = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(prim).ComputeAlignedBox()
        c = (bbox.GetMin() + bbox.GetMax()) / 2
        UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(c[0], c[1], c[2] + 1.5))
        UsdGeom.Gprim(cyl).CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.3, 0.0)])

    def _save(self):
        from infrasim.isaac_ext.scenario_io import scenario_to_dict, write_json, write_usd_layer

        name = self._name_field.model.get_value_as_string() or "authored"
        scenario = scenario_to_dict(
            name,
            {"t_start": 0.0, "t_end": 1.0, "dt": 1.0},
            self._loads, {})
        os.makedirs(os.path.join(self._out_dir, "scenarios"), exist_ok=True)
        jpath = os.path.join(self._out_dir, "scenarios", f"{name}.json")
        upath = os.path.join(self._out_dir, "scenarios", f"{name}.usda")
        write_json(scenario, jpath)
        try:
            if os.path.exists(upath):
                os.remove(upath)
            write_usd_layer(scenario, upath)
        except Exception as e:  # noqa: BLE001
            self._status.text = f"JSON saved. USD layer skipped: {e}"
            return
        self._status.text = f"Saved {name}: {len(self._loads)} load(s)\n{jpath}"

    def _clear(self):
        self._loads = []
        self._loads_label.text = "Loads: 0"
        self._status.text = "Cleared."

    def on_shutdown(self):
        self._sub = None
        self._window = None
