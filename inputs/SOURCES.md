# Input images and licences

All three images ship with **scikit-image 0.26.0** (`skimage.data`, BSD-3-Clause package). They were copied from the package's data folder and saved as RGB PNG without other changes. No resizing was needed: the originals are 741×500 and 451×300.

| File | skimage source | Content | Licence / credit |
|---|---|---|---|
| `A_motorcycle_view1.png` | `motorcycle_left.png` (`skimage.data.stereo_motorcycle()[0]`) | Motorcycle, left camera | Middlebury 2014 stereo dataset (Scharstein et al., GCPR 2014). It is distributed with scikit-image for research and education, and the dataset asks users to cite the paper. |
| `B_motorcycle_view2.png` | `motorcycle_right.png` (`skimage.data.stereo_motorcycle()[1]`) | Same motorcycle, right camera (a second, horizontally shifted viewpoint) | Same as above |
| `C_cat.png` | `chelsea.png` (`skimage.data.chelsea()`) | Chelsea the cat | CC0 (Stefan van der Walt), "No copyright restrictions" |

Citation: D. Scharstein, H. Hirschmüller, Y. Kitajima, G. Krathwohl, N. Nesic, X. Wang, P. Westling. *High-resolution stereo datasets with subpixel-accurate ground truth.* GCPR 2014.

To regenerate the files:
```python
import skimage.data as d; from PIL import Image
l, r, _ = d.stereo_motorcycle()
Image.fromarray(l).save("A_motorcycle_view1.png"); Image.fromarray(r).save("B_motorcycle_view2.png")
Image.fromarray(d.chelsea()).save("C_cat.png")
```
To use your own photos instead, replace the three files and keep their names. Use two photos of one object from different angles, plus one photo of a different object.
