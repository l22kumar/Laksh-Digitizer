"""
NE111 Term Project - Plot Digitizer (Streamlit)

Install the modules first (run these in a terminal):
    pip install streamlit
    pip install streamlit-image-coordinates
    pip install pillow
    pip install numpy
    pip install pandas
Or all at once:
    pip install -r requirements.txt

Run the app locally with:
    streamlit run app.py

Workflow
  1. Upload an image of a plot (png, jpg, gif, tiff, ...; colour or greyscale).
  2. Name the axes, choose linear/log scales, and type the values of three
     calibration points (origin, a point on the X axis, a point on the Y axis).
  3. Click those three points on the image.
  4. Click data points. Each dataset has its own colour and name.
  5. Download the CSV.

Rotated scans work because calibration is an affine mapping built from the three
clicked points, so the axes do not need to be horizontal/vertical in the image.
"""

import csv  # standard library: writes the CSV file in the required layout
import io  # standard library: in-memory text buffer to hold the CSV
import math  # standard library: log10 and other math helpers

import numpy as np  # numerical arrays and linear algebra (matrix inverse)
import pandas as pd  # DataFrame used by the editable data table
import streamlit as st  # the web-app framework
from PIL import Image, ImageDraw, ImageFont, ImageOps  # Pillow: open, resize, and draw on images
from streamlit_image_coordinates import streamlit_image_coordinates  # image widget that reports click positions

import sys  # standard library: lets us exit with a message

# Streamlit apps must be started with "streamlit run <file>.py", NOT "python <file>.py".
# If this script was started the wrong way, explain and exit instead of crashing later.
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx  # returns None outside "streamlit run"
    _running_in_streamlit = get_script_run_ctx() is not None  # True only under "streamlit run"
except Exception:  # very old/new Streamlit layouts: assume it is fine
    _running_in_streamlit = True
if not _running_in_streamlit:  # started with plain "python"
    print("\nThis is a Streamlit app. Start it with:\n\n    streamlit run " + sys.argv[0] + "\n")
    sys.exit(0)  # stop here with a clear message

# Configure the page (must be the first Streamlit call): tab title, icon, and a wide layout.
st.set_page_config(page_title="Laksh Kumar Digitizer", page_icon="🎯", layout="wide")

# ---------------- Custom theme: red, dark red and pitch black ----------------
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;600;800&display=swap');
/* page background: pitch black with a faint red glow in the top corner */
.stApp { background: radial-gradient(circle at 12% 0%, #2a0000 0%, #0a0a0a 38%, #000000 100%); color: #f5f5f5; font-family: 'Inter', sans-serif; }
/* hide Streamlit's default header bar and footer for a cleaner look */
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
/* leave room at the bottom for the fixed credit bar */
.block-container { padding-top: 1.5rem; padding-bottom: 4rem; }
/* sidebar: near-black with a red edge */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #160000 0%, #050505 100%); border-right: 3px solid #e10600; }
/* headings: condensed poster font, red section titles */
h1, h2, h3 { font-family: 'Bebas Neue', sans-serif !important; letter-spacing: 1.5px; }
section[data-testid="stSidebar"] h2 { color: #ff2a1f; border-bottom: 2px solid #8b0000; padding-bottom: 4px; text-transform: uppercase; }
.main h3 { color: #ff2a1f; text-transform: uppercase; }
/* buttons: red gradient, lift and glow on hover */
.stButton > button, .stDownloadButton > button { background: linear-gradient(135deg, #e10600, #8b0000); color: #fff; border: 1px solid #ff3b30; border-radius: 8px; font-weight: 800; letter-spacing: .5px; transition: all .15s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); box-shadow: 0 0 14px #e10600; border-color: #fff; color: #fff; }
.stButton > button:disabled, .stDownloadButton > button:disabled { background: #1c1c1c; border-color: #333; color: #777; box-shadow: none; transform: none; }
/* inputs: black fields with dark red borders, bright red when focused */
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div { background: #0d0d0d !important; border: 1px solid #5a0000 !important; border-radius: 8px; }
div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within { border-color: #ff2a1f !important; box-shadow: 0 0 8px #e10600; }
/* file uploader drop zone */
section[data-testid="stFileUploaderDropzone"] { background: #0d0d0d; border: 2px dashed #e10600; border-radius: 10px; }
/* alert boxes (info / success / warning): dark with a thick red edge */
div[data-testid="stAlert"] { background: #120505 !important; border: 1px solid #5a0000; border-left: 6px solid #e10600; border-radius: 8px; color: #f5f5f5; }
/* sliders and radio buttons in red */
div[data-baseweb="slider"] div[role="slider"] { background: #e10600 !important; box-shadow: 0 0 8px #e10600; }
div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child { border-color: #e10600 !important; }
/* tabs for the data tables */
button[data-baseweb="tab"] { font-weight: 800; color: #bbb; }
button[data-baseweb="tab"][aria-selected="true"] { color: #ff2a1f; }
div[data-baseweb="tab-highlight"] { background-color: #e10600 !important; }
/* the clickable image frame */
iframe { border: 2px solid #8b0000; border-radius: 10px; box-shadow: 0 0 22px rgba(225, 6, 0, .35); }
/* hero banner at the top of the page */
.hero { background: linear-gradient(120deg, #000000 0%, #5c0000 45%, #e10600 100%); border: 1px solid #ff3b30; border-radius: 14px; padding: 18px 28px; margin-bottom: 14px; box-shadow: 0 0 28px rgba(225, 6, 0, .45); }
.hero h1 { margin: 0; font-size: 3.4rem; color: #fff; text-shadow: 3px 3px 0 #000; line-height: 1; }
.hero p { margin: 6px 0 0 0; color: #ffd6d2; font-weight: 600; letter-spacing: 1px; }
.hero .badge { display: inline-block; margin-top: 10px; background: #000; color: #ff2a1f; border: 1px solid #ff2a1f; border-radius: 999px; padding: 3px 14px; font-weight: 800; letter-spacing: 2px; font-size: .8rem; }
/* credit bar fixed to the bottom of the screen */
.credit-bar { position: fixed; left: 0; right: 0; bottom: 0; z-index: 999; text-align: center; padding: 7px 0; background: linear-gradient(90deg, #000, #8b0000, #000); border-top: 2px solid #e10600; color: #fff; font-weight: 800; letter-spacing: 4px; font-size: .8rem; }
</style>
<div class="credit-bar">MADE BY LAKSH KUMAR</div>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)  # inject the CSS and the credit bar into the page

# Colours handed out to datasets in order; each new dataset gets the next colour.
PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#008080", "#9a6324", "#f032e6", "#808000", "#000075",
]
# The four "click modes": three calibration clicks, then digitizing.
MODES = [
    "1 · Click the ORIGIN point",
    "2 · Click the X-axis point",
    "3 · Click the Y-axis point",
    "4 · Digitize data points",
]
CAL_KEYS = ["origin", "x", "y"]  # names of the three calibration points
CAL_COLOR = "#000000"  # colour of the calibration crosshairs (black)


# --------------------------------------------------------------------------
# State helpers (st.session_state keeps data alive between Streamlit reruns)
# --------------------------------------------------------------------------
def new_dataset():
    """Create and return a new, empty dataset dictionary."""
    ss = st.session_state  # shorthand for the session state
    i = ss.next_id  # unique id for this dataset
    ss.next_id += 1  # increment the counter for the next dataset
    return {
        "id": i,  # unique id (used in widget keys)
        "name": f"Dataset {i}",  # default name, editable by the user
        "color": PALETTE[(i - 1) % len(PALETTE)],  # colour, cycling through the palette
        "points": [],  # clicked points as PIXEL coords in the ORIGINAL image: [px, py]
        "ver": 0,  # version counter; bumping it resets the table editor widget
    }


def add_dataset():
    """Append a new dataset and make it the active one."""
    ss = st.session_state  # shorthand
    d = new_dataset()  # build the dataset
    ss.datasets.append(d)  # add it to the list
    ss.active_id = d["id"]  # select it as the active dataset


def delete_active():
    """Delete the active dataset (always leaving at least one)."""
    ss = st.session_state  # shorthand
    ss.datasets = [d for d in ss.datasets if d["id"] != ss.active_id]  # keep all but the active one
    if ss.datasets:  # if some datasets remain...
        ss.active_id = ss.datasets[-1]["id"]  # ...select the last one
    else:  # if we deleted the only dataset...
        add_dataset()  # ...create a fresh empty one


def active_ds():
    """Return the currently selected dataset dictionary."""
    ss = st.session_state  # shorthand
    for d in ss.datasets:  # look through all datasets
        if d["id"] == ss.active_id:  # find the one whose id matches
            return d  # return it
    return ss.datasets[0]  # fallback: first dataset


def undo_point():
    """Remove the last clicked point of the active dataset."""
    ds = active_ds()  # get the active dataset
    if ds["points"]:  # only if it has points
        ds["points"].pop()  # remove the most recent point
        ds["ver"] += 1  # reset the table editor so it shows the new data


def clear_points():
    """Remove every point from the active dataset."""
    ds = active_ds()  # get the active dataset
    ds["points"] = []  # empty the list
    ds["ver"] += 1  # reset the table editor


def reset_calibration():
    """Forget the three calibration clicks and go back to step 1."""
    st.session_state.cal = {k: None for k in CAL_KEYS}  # no calibration points set
    st.session_state.mode_radio = MODES[0]  # back to "click the origin"


def init_state():
    """Create all session-state variables the first time the app runs."""
    ss = st.session_state  # shorthand
    ss.setdefault("datasets", [])  # list of dataset dictionaries
    ss.setdefault("next_id", 1)  # counter for dataset ids
    ss.setdefault("cal", {k: None for k in CAL_KEYS})  # calibration click positions (pixels)
    ss.setdefault("img", None)  # the loaded PIL image
    ss.setdefault("img_id", None)  # identifier of the loaded file (name + size)
    ss.setdefault("last_click", None)  # last processed click (prevents double-counting)
    if not ss.datasets:  # first run: no datasets yet
        add_dataset()  # create "Dataset 1"
    ss.setdefault("active_id", ss.datasets[0]["id"])  # which dataset is selected
    ss.setdefault("mode_radio", MODES[0])  # which click mode is selected
    # A click handler cannot change a radio button that is already drawn, so it leaves a
    # "pending_mode" note; we apply it here, before the radio is created on this run.
    if "pending_mode" in ss:
        ss.mode_radio = ss.pop("pending_mode")  # apply and remove the note


# --------------------------------------------------------------------------
# Image loading
# --------------------------------------------------------------------------
def load_image(file) -> Image.Image:
    """Open png/jpg/gif/tiff etc. (colour or greyscale) and return an RGB image."""
    img = Image.open(file)  # let Pillow detect the format and open it
    try:
        img.seek(0)  # use the first frame of multi-page TIFFs / animated GIFs
    except Exception:  # single-frame images may not support seek
        pass  # that is fine, ignore it
    img = ImageOps.exif_transpose(img)  # honour camera/phone rotation tags

    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):  # 16-bit / float greyscale (some TIFFs)
        arr = np.array(img).astype(float)  # convert to a float array
        rng = arr.max() - arr.min()  # dynamic range of the pixel values
        arr = (arr - arr.min()) / (rng if rng else 1.0) * 255.0  # stretch to 0-255
        img = Image.fromarray(arr.astype(np.uint8))  # back to an 8-bit image

    # Images with transparency: paste onto white so transparent areas are not black.
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")  # make sure there is an alpha channel
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))  # opaque white background
        bg.alpha_composite(img)  # draw the image on top of it
        img = bg  # use the composited result

    return img.convert("RGB")  # greyscale, palette, CMYK, etc. all become plain RGB


# --------------------------------------------------------------------------
# Calibration (affine mapping: works for rotated scans and log axes)
# --------------------------------------------------------------------------
class Transform:
    """Converts between image pixels and plot (data) coordinates."""

    def __init__(self, O, M, vals, logx, logy):
        self.O = O  # pixel position of the origin calibration point
        self.M = M  # 2x2 matrix whose columns are the pixel vectors along the x and y axes
        self.Minv = np.linalg.inv(M)  # its inverse (pixel offset -> axis fractions)
        self.u0, self.u1, self.v0, self.v1 = vals  # axis values (already log10'd if the axis is log)
        self.logx = logx  # is the x axis logarithmic?
        self.logy = logy  # is the y axis logarithmic?

    def to_data(self, p):
        """Pixel position -> (x, y) data values."""
        a, b = self.Minv @ (np.asarray(p, dtype=float) - self.O)  # fractions along the x and y axis vectors
        u = self.u0 + a * (self.u1 - self.u0)  # linear (or log10) x value
        v = self.v0 + b * (self.v1 - self.v0)  # linear (or log10) y value
        return (10 ** u if self.logx else u, 10 ** v if self.logy else v)  # undo log10 on log axes

    def to_pixel(self, x, y):
        """(x, y) data values -> pixel position (used when the user edits the table)."""
        if (self.logx and x <= 0) or (self.logy and y <= 0):  # log of a non-positive number is undefined
            return None  # signal "cannot convert"
        u = math.log10(x) if self.logx else x  # x in the axis' linear/log space
        v = math.log10(y) if self.logy else y  # y in the axis' linear/log space
        a = (u - self.u0) / (self.u1 - self.u0)  # fraction along the x axis vector
        b = (v - self.v0) / (self.v1 - self.v0)  # fraction along the y axis vector
        p = self.O + self.M @ np.array([a, b])  # back to pixel coordinates
        return [float(p[0]), float(p[1])]  # plain Python floats


def build_transform(x0s, y0s, x1s, y1s, logx, logy):
    """Build a Transform from the clicked points and typed values.
    Returns (transform, None) on success or (None, error_message) on failure."""
    cal = st.session_state.cal  # the three clicked pixel positions
    if any(cal[k] is None for k in CAL_KEYS):  # not all three clicked yet
        return None, "Click the origin, X-axis and Y-axis calibration points on the image."
    try:
        x0, y0, x1, y1 = (float(s) for s in (x0s, y0s, x1s, y1s))  # text boxes -> numbers
    except ValueError:  # something was not a number
        return None, "Calibration values must be numbers (e.g. 0.5 or 1e-3)."
    if logx and (x0 <= 0 or x1 <= 0):  # log axes need positive values
        return None, "Log X axis: the calibration X values must be greater than 0."
    if logy and (y0 <= 0 or y1 <= 0):  # same check for y
        return None, "Log Y axis: the calibration Y values must be greater than 0."
    fx = math.log10 if logx else (lambda v: v)  # function applied to x values (log10 or identity)
    fy = math.log10 if logy else (lambda v: v)  # function applied to y values
    u0, u1, v0, v1 = fx(x0), fx(x1), fy(y0), fy(y1)  # axis values in linear/log space
    if u0 == u1:  # the x calibration values must differ
        return None, "The origin and X-axis points need different X values."
    if v0 == v1:  # the y calibration values must differ
        return None, "The origin and Y-axis points need different Y values."
    O = np.array(cal["origin"], dtype=float)  # origin pixel position
    ex = np.array(cal["x"], dtype=float) - O  # pixel vector from origin to the x-axis point
    ey = np.array(cal["y"], dtype=float) - O  # pixel vector from origin to the y-axis point
    M = np.column_stack([ex, ey])  # matrix with those two vectors as columns
    if abs(np.linalg.det(M)) < 1e-6:  # determinant ~0 means the points lie on one line
        return None, "Calibration points are in a line - choose points that are not collinear."
    return Transform(O, M, (u0, u1, v0, v1), logx, logy), None  # success


# --------------------------------------------------------------------------
# Drawing the image (zoomed view + markers)
# --------------------------------------------------------------------------
def render_view(img, zoom, panx, pany, D, cal_pts, datasets):
    """Return the image to display (cropped/zoomed with markers) and the crop geometry."""
    W, H = img.size  # original image size in pixels
    wv, hv = W / zoom, H / zoom  # size of the visible window (smaller when zoomed in)
    left = panx / 100.0 * (W - wv)  # left edge of the window, from the pan slider
    top = pany / 100.0 * (H - hv)  # top edge of the window, from the pan slider
    s = D / wv  # scale factor: original pixels -> displayed pixels
    Dh = max(1, int(round(hv * s)))  # displayed height (keeps the aspect ratio)
    # Crop the visible window and resize it to the display width in one step.
    disp = img.resize((D, Dh), Image.LANCZOS, box=(left, top, left + wv, top + hv))
    draw = ImageDraw.Draw(disp)  # drawing tool for the markers
    font = ImageFont.load_default()  # built-in font for the O / X / Y labels

    def to_disp(p):
        """Original-image pixel -> displayed pixel."""
        return ((p[0] - left) * s, (p[1] - top) * s)

    r = 5  # radius of the data-point markers
    for ds in datasets:  # every dataset...
        for p in ds["points"]:  # ...every point in it
            x, y = to_disp(p)  # where it appears on screen
            if -r <= x <= D + r and -r <= y <= Dh + r:  # only draw if inside the visible window
                draw.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], fill="white")  # white outline
                draw.ellipse([x - r, y - r, x + r, y + r], fill=ds["color"])  # dataset-coloured dot

    for key, label in zip(CAL_KEYS, ["O", "X", "Y"]):  # the three calibration points
        p = cal_pts.get(key)  # its pixel position (or None)
        if p is None:  # not clicked yet
            continue  # skip it
        x, y = to_disp(p)  # where it appears on screen
        if -20 <= x <= D + 20 and -20 <= y <= Dh + 20:  # only draw if (nearly) visible
            draw.line([x - 9, y, x + 9, y], fill="white", width=4)  # white halo, horizontal bar
            draw.line([x, y - 9, x, y + 9], fill="white", width=4)  # white halo, vertical bar
            draw.line([x - 8, y, x + 8, y], fill=CAL_COLOR, width=2)  # black horizontal bar
            draw.line([x, y - 8, x, y + 8], fill=CAL_COLOR, width=2)  # black vertical bar
            draw.text((x + 10, y - 14), label, fill=CAL_COLOR, font=font)  # "O", "X" or "Y"
    return disp, (left, top, wv, hv)  # image to show + crop info (needed to map clicks back)


# --------------------------------------------------------------------------
# CSV export
# --------------------------------------------------------------------------
def build_csv(tf, x_label, y_label, decimals=2):
    """Return the CSV text: row 1 dataset names, row 2 axis labels, then x/y values."""
    cols = [  # one (name, list of (x, y)) entry per dataset
        (ds["name"], [tf.to_data(p) for p in ds["points"]])
        for ds in st.session_state.datasets
    ]
    n = max((len(v) for _, v in cols), default=0)  # number of data rows = longest dataset
    buf = io.StringIO()  # in-memory "file"
    w = csv.writer(buf)  # CSV writer that handles quoting/commas for us
    w.writerow([c for name, _ in cols for c in (name, "")])  # row 1: dataset name over each x column
    w.writerow([c for _ in cols for c in (x_label, y_label)])  # row 2: x and y labels for each dataset
    for i in range(n):  # one CSV row per point index
        row = []  # values for this row
        for _, v in cols:  # go through each dataset
            row += [f"{v[i][0]:.{decimals}f}", f"{v[i][1]:.{decimals}f}"] if i < len(v) else ["", ""]  # x,y rounded, or blanks if shorter
        w.writerow(row)  # write the row
    return buf.getvalue()  # the whole CSV as one string


# --------------------------------------------------------------------------
# App body (Streamlit reruns this top-to-bottom on every interaction)
# --------------------------------------------------------------------------
init_state()  # make sure all session-state variables exist
ss = st.session_state  # shorthand

st.markdown(  # big red/black banner at the top of the page
    "<div class='hero'><h1>🎯 PLOT DIGITIZER</h1>"
    "<p>CLICK. CALIBRATE. EXTRACT THE DATA.</p>"
    "<span class='badge'>MADE BY LAKSH KUMAR</span></div>",
    unsafe_allow_html=True,  # needed so the HTML/CSS classes are applied
)

# ---------------- Sidebar: all the settings ----------------
with st.sidebar:  # everything indented here appears in the left sidebar
    st.header("1 · Image")  # section heading
    up = st.file_uploader(  # file upload dialogue
        "Upload a plot image",
        type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"],  # allowed file types
        help="Colour or greyscale. Multi-page TIFFs use the first page.",  # tooltip
    )
    if up is not None:  # a file has been chosen
        fid = f"{up.name}-{up.size}"  # simple identifier of this file
        if fid != ss.img_id:  # it is a NEW file (not just a rerun)
            try:
                ss.img = load_image(up)  # decode and store the image
                ss.img_id = fid  # remember which file this is
                ss.cal = {k: None for k in CAL_KEYS}  # clear old calibration
                ss.last_click = None  # clear click memory
                ss.mode_radio = MODES[0]  # start at step 1 again
                for d in ss.datasets:  # old points belong to the old image...
                    d["points"] = []  # ...so remove them
                    d["ver"] += 1  # and refresh the tables
            except Exception as e:  # unreadable / corrupt file
                st.error(f"Could not open that image: {e}")  # tell the user

    st.header("2 · Axes")  # section heading
    x_label = st.text_input("X axis label", value="x")  # name of the x axis
    y_label = st.text_input("Y axis label", value="y")  # name of the y axis
    c1, c2 = st.columns(2)  # two side-by-side columns
    logx = c1.checkbox("Log X axis")  # is x logarithmic?
    logy = c2.checkbox("Log Y axis")  # is y logarithmic? (both ticked = log-log; one = semi-log)

    st.markdown("**Calibration values** (read from the tick labels)")  # sub-heading
    st.caption(  # short help text
        "Pick three reference points on the plot: an origin point, another point "
        "along the X axis, and another along the Y axis. Enter their values here, "
        "then click them on the image. Points far apart give better accuracy. "
        "For log axes use real values (e.g. 1, 10, 100), not exponents."
    )
    a, b = st.columns(2)  # two columns for compact inputs
    x0s = a.text_input("Origin X", value="0")  # x value at the origin point
    y0s = b.text_input("Origin Y", value="0")  # y value at the origin point
    x1s = a.text_input("X-axis point: X", value="10")  # x value at the x-axis point
    y1s = b.text_input("Y-axis point: Y", value="10")  # y value at the y-axis point
    st.button("Reset calibration", on_click=reset_calibration, use_container_width=True)  # redo calibration

    tf, tf_err = build_transform(x0s, y0s, x1s, y1s, logx, logy)  # try to build the pixel<->data mapping

    st.header("3 · Datasets")  # section heading
    st.selectbox(  # choose which dataset new clicks go to
        "Active dataset",
        options=[d["id"] for d in ss.datasets],  # the ids are the options...
        format_func=lambda i: next(d["name"] for d in ss.datasets if d["id"] == i),  # ...but show names
        key="active_id",  # stored directly in session state
    )
    ds = active_ds()  # the selected dataset
    new_name = st.text_input("Dataset name", value=ds["name"], key=f"name_{ds['id']}")  # rename it
    ds["name"] = new_name.strip() or f"Dataset {ds['id']}"  # save the name (fall back if left blank)
    st.markdown(  # coloured dot + point count
        f"<span style='color:{ds['color']};font-size:1.3em'>●</span> "
        f"Points in this dataset: **{len(ds['points'])}**",
        unsafe_allow_html=True,  # needed to colour the dot
    )
    b1, b2 = st.columns(2)  # two buttons side by side
    b1.button("➕ New dataset", on_click=add_dataset, use_container_width=True)  # add a dataset
    b2.button("🗑️ Delete dataset", on_click=delete_active, use_container_width=True)  # delete the active one

    decimals = st.number_input("Decimal places", min_value=0, max_value=8, value=2, step=1)  # how many decimals to show/export
    
    st.header("4 · Export")  # section heading
    if tf is not None and any(d["points"] for d in ss.datasets):  # calibrated and has data
        st.download_button(  # CSV download button
            "⬇️ Download CSV",
            data=build_csv(tf, x_label, y_label, int(decimals)),  # the CSV text, rounded,  # the CSV text
            file_name="digitized_data.csv",  # name of the downloaded file
            mime="text/csv",  # file type
            use_container_width=True,
            type="primary",  # highlighted button
        )
    else:  # nothing to export yet
        st.button("⬇️ Download CSV", disabled=True, use_container_width=True)  # greyed-out placeholder
        st.caption("Calibrate and add at least one point to enable export.")  # explain why

    with st.expander("Display settings"):  # collapsible extra settings
        D = st.slider("Image width (px)", 500, 1400, 900, 50)  # on-screen width of the image

# ---------------- Main area ----------------
if ss.img is None:  # no image uploaded yet
    st.info("👈 Upload an image in the sidebar to get started.")  # prompt the user
    st.markdown(  # short instructions
        """
        **How it works**
        1. **Upload** a picture of a plot (PNG, JPG, GIF or TIFF; colour or greyscale).
        2. **Name your axes** and pick linear or log scales.
        3. **Calibrate:** type the values of three reference points, then click them on the image
           (origin, a point on the X axis, a point on the Y axis). A tilted scan is fine - the
           calibration follows the axes as they appear in the image.
        4. **Digitize:** click along each curve. Use *New dataset* for each additional line.
        5. **Download** the CSV from the sidebar.
        """
    )
    st.stop()  # stop here; nothing else to show without an image

img = ss.img  # the loaded image
W, H = img.size  # its size in pixels

v1, v2, v3 = st.columns([2, 2, 2])  # three equal columns for the view controls
zoom = v1.slider("🔍 Zoom", 1.0, 8.0, 1.0, 0.25, help="Zoom in to place points more precisely.")  # zoom level
panx = v2.slider("Pan left ↔ right (%)", 0, 100, 50, disabled=zoom == 1.0)  # horizontal pan (needs zoom)
pany = v3.slider("Pan up ↕ down (%)", 0, 100, 50, disabled=zoom == 1.0)  # vertical pan (needs zoom)

m1, m2 = st.columns([3, 1])  # wide column for the mode, narrow one for undo
with m1:
    st.radio("Click mode", MODES, key="mode_radio", horizontal=True)  # choose what a click does
with m2:
    st.button("↩️ Undo last point", on_click=undo_point, key="undo_main", use_container_width=True)  # undo

mode_idx = MODES.index(ss.mode_radio)  # 0-3: which mode is selected
cal_done = " ".join(  # checklist of which calibration points are set
    f"{'✅' if ss.cal[k] else '⬜'} {n}" for k, n in zip(CAL_KEYS, ["Origin", "X-axis", "Y-axis"])
)
if mode_idx < 3:  # calibration modes
    st.info(f"**Calibration** — {cal_done}.  Click the **{['origin', 'X-axis', 'Y-axis'][mode_idx]}** point on the image.")
elif tf is None:  # digitizing but calibration is incomplete/invalid
    st.warning(tf_err)  # explain what is wrong
else:  # digitizing and everything is fine
    st.success(
        f"**Digitizing “{ds['name']}”** — click on the plot to add points. "
        "Use *Undo last point* to remove the last one."
    )
if mode_idx < 3 and tf_err and all(ss.cal[k] for k in CAL_KEYS):  # all clicked but values are invalid
    st.warning(tf_err)  # show the reason (e.g. log axis with value 0)

# Build the picture with all markers drawn on it.
disp, (left, top, wv, hv) = render_view(img, zoom, panx, pany, D, ss.cal, ss.datasets)
# Show it. The widget returns the position of the latest click (in displayed-image pixels).
res = streamlit_image_coordinates(disp, width=D, key=f"canvas_{ss.img_id}")

if res is not None:  # the user has clicked at some point
    cid = (res.get("unix_time"), res["x"], res["y"])  # unique signature of this click
    if cid != ss.last_click:  # only act if it is a NEW click (not a rerun of an old one)
        ss.last_click = cid  # remember it
        px = left + res["x"] * wv / res["width"]  # displayed x -> original-image x
        py = top + res["y"] * hv / res["height"]  # displayed y -> original-image y
        px = min(max(px, 0.0), W - 1.0)  # keep inside the image horizontally
        py = min(max(py, 0.0), H - 1.0)  # keep inside the image vertically
        if mode_idx < 3:  # calibration click
            ss.cal[CAL_KEYS[mode_idx]] = (px, py)  # store this calibration point
            ss.pending_mode = MODES[mode_idx + 1]  # auto-advance to the next step
            st.rerun()  # redraw immediately with the new marker
        elif tf is None:  # digitizing before calibration is valid
            st.warning("Finish calibration first: " + (tf_err or ""))  # refuse the click
        else:  # a normal data click
            ds["points"].append([px, py])  # add the point to the active dataset
            ds["ver"] += 1  # refresh the table editor
            st.rerun()  # redraw immediately with the new marker

# ---------------- Live, editable data tables (bonus feature) ----------------
st.subheader("Digitized data")  # section heading
if tf is None:  # not calibrated yet
    st.caption("The data tables appear here once calibration is complete.")  # nothing to show
else:
    st.caption("Edit a value, add a row or delete a row — the marks on the image update automatically.")
    tabs = st.tabs([f"{d['name']} ({len(d['points'])})" for d in ss.datasets])  # one tab per dataset
    for tab, d in zip(tabs, list(ss.datasets)):  # fill each tab
        with tab:
            rows = [tf.to_data(p) for p in d["points"]]  # pixel points -> data values
            df = pd.DataFrame(rows, columns=["x", "y"], dtype=float)  # table of those values
            edited = st.data_editor(  # editable table
                df,
                num_rows="dynamic",  # allow adding/deleting rows
                hide_index=True,  # no row-number column
                use_container_width=True,  # fill the width
                key=f"ed_{d['id']}_{d['ver']}",  # new key whenever points change -> table refreshes
                column_config={  # show the user's axis labels as column headers
                    "x": st.column_config.NumberColumn(x_label, format=f"%.{int(decimals)}f"),
                    "y": st.column_config.NumberColumn(y_label, format=f"%.{int(decimals)}f"),
                },
            )
            valid = edited.dropna()  # ignore half-filled rows
            changed = len(valid) != len(df) or (  # a row was added/removed...
                len(df) > 0 and not np.allclose(valid.values, df.values, rtol=1e-7, atol=1e-12)  # ...or a value changed
            )
            if changed:  # the user edited the table
                new_pts = []  # rebuild the pixel points from the edited values
                for x, y in valid.values:  # each edited row
                    p = tf.to_pixel(float(x), float(y))  # data -> pixel
                    if p is not None:  # skip impossible values (e.g. log of 0)
                        new_pts.append(p)  # keep the point
                d["points"] = new_pts  # replace the dataset's points
                d["ver"] += 1  # refresh the table editor
                st.rerun()  # redraw the image with the updated marks