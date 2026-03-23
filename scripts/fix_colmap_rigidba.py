"""One-shot patch: fix rigid_ba() in data/colmap/colmap.py"""
import pathlib, textwrap

fp = pathlib.Path("/home/huakanghui/code/HUGSIM/data/colmap/colmap.py")
src = fp.read_text()

OLD = textwrap.dedent("""\
    def rigid_ba(self, path_rigid):
        # Try rig_bundle_adjuster first (COLMAP <= 3.8), then bundle_adjuster
        # with --BundleAdjustment.rig_config_path (COLMAP >= 3.10).
        # COLMAP 3.9.x has neither — fall back to extrinsics-locked BA so that
        # individual camera poses cannot drift away from their prior values.
        import shutil
        ret = self([
            'colmap', 'rig_bundle_adjuster',
            '--input_path', self.path_tri,
            '--output_path', self.path_ba,
            '--rig_config_path', path_rigid,
            '--BundleAdjustment.refine_focal_length', '0',
            '--BundleAdjustment.refine_principal_point', '0',
            '--BundleAdjustment.refine_extra_params', '0',
            '--BundleAdjustment.max_num_iterations', '100',
        ])
        if ret != 0:
            print("[WARN] rig_bundle_adjuster unavailable, trying bundle_adjuster with rig_config_path...")
            ret = self([
                'colmap', 'bundle_adjuster',
                '--input_path', self.path_tri,
                '--output_path', self.path_ba,
                '--BundleAdjustment.rig_config_path', path_rigid,
                '--BundleAdjustment.refine_focal_length', '0',
                '--BundleAdjustment.refine_principal_point', '0',
                '--BundleAdjustment.refine_extra_params', '0',
                '--BundleAdjustment.max_num_iterations', '100',
            ])
        if ret != 0:
            print("[WARN] Rig-constrained BA not supported by this COLMAP version.")
            print("[WARN] Falling back to extrinsics-LOCKED BA (poses will NOT be refined).")
            print("[WARN] The original prior poses will be kept as-is.")
            # Copy triangulated model directly — no BA drift possible
            os.makedirs(self.path_ba, exist_ok=True)
            for fn in ['cameras.bin', 'images.bin', 'points3D.bin']:
                src = os.path.join(self.path_tri, fn)
                dst = os.path.join(self.path_ba, fn)
                if os.path.exists(src):
                    shutil.copy2(src, dst)""")

NEW = textwrap.dedent("""\
    def rigid_ba(self, path_rigid):
        import shutil

        # Attempt 1: rig_bundle_adjuster (COLMAP 3.8 / 3.9)
        ret = self([
            'colmap', 'rig_bundle_adjuster',
            '--input_path', self.path_tri,
            '--output_path', self.path_ba,
            '--rig_config_path', path_rigid,
            '--BundleAdjustment.refine_focal_length', '0',
            '--BundleAdjustment.refine_principal_point', '0',
            '--BundleAdjustment.refine_extra_params', '0',
            '--BundleAdjustment.max_num_iterations', '100',
        ])
        if ret == 0:
            print("[INFO] rig_bundle_adjuster succeeded.")
            return

        # Attempt 2: bundle_adjuster with rig_config_path (COLMAP >= 3.10)
        print("[WARN] rig_bundle_adjuster failed, trying bundle_adjuster with rig_config_path...")
        ret = self([
            'colmap', 'bundle_adjuster',
            '--input_path', self.path_tri,
            '--output_path', self.path_ba,
            '--BundleAdjustment.rig_config_path', path_rigid,
            '--BundleAdjustment.refine_focal_length', '0',
            '--BundleAdjustment.refine_principal_point', '0',
            '--BundleAdjustment.refine_extra_params', '0',
            '--BundleAdjustment.max_num_iterations', '100',
        ])
        if ret == 0:
            print("[INFO] bundle_adjuster with rig_config_path succeeded.")
            return

        # Fallback: keep original prior poses — NEVER run unconstrained BA
        # on a multi-camera rig, as it causes catastrophic pose drift.
        print("[WARN] Rig-constrained BA not supported by this COLMAP version.")
        print("[WARN] Keeping original prior poses (no BA refinement).")
        os.makedirs(self.path_ba, exist_ok=True)
        for fn in ['cameras.bin', 'images.bin', 'points3D.bin']:
            src_f = os.path.join(self.path_tri, fn)
            dst_f = os.path.join(self.path_ba, fn)
            if os.path.exists(src_f):
                shutil.copy2(src_f, dst_f)""")

# indent 4 spaces (class method body)
OLD_indented = "\n".join("    " + line if line.strip() else line for line in OLD.splitlines())
NEW_indented = "\n".join("    " + line if line.strip() else line for line in NEW.splitlines())

if OLD_indented in src:
    src = src.replace(OLD_indented, NEW_indented)
    fp.write_text(src)
    print("OK: colmap.py rigid_ba patched successfully")
elif OLD in src:
    src = src.replace(OLD, NEW)
    fp.write_text(src)
    print("OK: colmap.py rigid_ba patched (no extra indent)")
else:
    print("ERROR: target block not found")
    idx = src.find("def rigid_ba")
    if idx >= 0:
        print(f"'def rigid_ba' found at char {idx}, showing context:")
        print(repr(src[idx:idx+120]))
