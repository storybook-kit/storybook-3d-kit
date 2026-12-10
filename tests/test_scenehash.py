"""storybook3d.scenehash hashes an image a node uses by its content, so a shot that paints pixels into an image builds
a different hash for different pixels and the same hash for the same ones."""
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np
from PIL import Image

from storybook3d import scenehash


def painted(first=0.5, colorspace="sRGB"):
    """An empty scene with a 4 x 4 generated image whose first channel is `first` and the rest 0.5."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    im = bpy.data.images.new("paint", 4, 4, alpha=True)
    im.colorspace_settings.name = colorspace                       # before the pixels: it regenerates the image
    px = np.full(4 * 4 * 4, 0.5, np.float32)
    px[0] = first
    im.pixels.foreach_set(px)
    return im


def through_material(im):
    m = bpy.data.materials.new("painted")
    m.node_tree.nodes.new("ShaderNodeTexImage").image = im
    return scenehash.scene_digest()


def through_socket(im):
    g = bpy.data.node_groups.new("painted", "GeometryNodeTree")
    g.nodes.new("GeometryNodeImageTexture").inputs["Image"].default_value = im
    return scenehash.scene_digest()


class Images(unittest.TestCase):
    def test_one_pixel_changes_the_hash(self):
        for use in (through_material, through_socket):
            with self.subTest(use.__name__):
                a, parts_a = use(painted(0.5))
                b, parts_b = use(painted(0.5))
                c, parts_c = use(painted(0.25))
                self.assertEqual(a, b)
                self.assertNotEqual(a, c)
                self.assertNotEqual(parts_a["image:paint"], parts_c["image:paint"])
                self.assertEqual({k for k in parts_a if parts_a[k] != parts_c[k]}, {"image:paint"})

    def test_colour_space_changes_the_hash(self):
        self.assertNotEqual(through_material(painted())[0], through_material(painted(colorspace="Non-Color"))[0])

    def test_a_file_by_its_path_and_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            def loaded(name, blue=40):
                Image.new("RGB", (4, 4), (120, 80, blue)).save(Path(d) / name)
                bpy.ops.wm.read_factory_settings(use_empty=True)
                im = bpy.data.images.load(str(Path(d) / name))
                im.name = "paint"
                return through_material(im)[0]

            self.assertEqual(loaded("a.png"), loaded("a.png"))
            self.assertNotEqual(loaded("a.png"), loaded("b.png"))          # the same pixels from another file
            self.assertNotEqual(loaded("a.png"), loaded("a.png", blue=41))  # the same file with other pixels

    def test_a_scene_without_images_has_no_image_parts(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.data.materials.new("plain").node_tree.nodes.new("ShaderNodeBsdfDiffuse")
        self.assertFalse([k for k in scenehash.scene_digest()[1] if k.startswith("image:")])


if __name__ == "__main__":
    unittest.main()
