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

import numpy as np  # numerical arrays and linear algebra (solving the calibration)
import pandas as pd  # DataFrame used to show the data tables
import streamlit as st  # the web-app framework
from PIL import Image, ImageDraw, ImageOps  # Pillow: open and draw on images
from streamlit_image_coordinates import streamlit_image_coordinates  # image widget that reports click positions

# Configure the page (must be the first Streamlit call): tab title, icon, and a wide layout.
st.set_page_config(page_title="Laksh Kumar Digitizer", page_icon="🎯", layout="wide")
st.title("🎯 Plot Digitizer")  # big title at the top of the page
st.caption("MADE BY LAKSH KUMAR")  # credit line

# Colours handed out to datasets in order; each new dataset gets the next colour.
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
          "#008080", "#9a6324", "#f032e6", "#808000", "#000075"]
CAL_NAMES = ["origin", "X-axis point", "Y-axis point"]  # the three calibration clicks, in order

# st.session_state keeps data alive between Streamlit reruns.
ss = st.session_state  # shorthand for the session state
ss.setdefault("cal", [])  # clicked calibration points as PIXEL coords: [(px, py), ...] (max 3)
ss.setdefault("data", {"Dataset 1": []})  # dataset name -> list of clicked PIXEL points
ss.setdefault("img", None)  # the loaded PIL image
ss.setdefault("img_id", None)  # identifier of the loaded file (name + size)
ss.setdefault("last_click", None)  # last processed click (prevents double-counting)

# ---------------- Sidebar: all the settings ----------------
with st.sidebar:  # everything indented here appears in the left sidebar
    st.header("1 · Image")  # section heading
    up = st.file_uploader(  # file upload dialogue
        "Upload a plot image",
        type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"],  # allowed file types
    )
    if up is not None and f"{up.name}-{up.size}" != ss.img_id:  # a NEW file (not just a rerun)
        img = ImageOps.exif_transpose(Image.open(up))  # open it and honour camera/phone rotation tags
        if img.mode in ("I;16", "I", "F"):  # 16-bit / float greyscale (some TIFFs)
            arr = np.array(img).astype(float)  # convert to a float array
            arr = (arr - arr.min()) / ((arr.max() - arr.min()) or 1) * 255  # stretch to 0-255
            img = Image.fromarray(arr.astype(np.uint8))  # back to an 8-bit image
        if img.mode in ("RGBA", "LA", "P"):  # images that may have transparency
            img = img.convert("RGBA")  # make sure there is an alpha channel
            bg = Image.new("RGBA", img.size, "white")  # opaque white background
            bg.alpha_composite(img)  # draw the image on top of it
            img = bg  # use the composited result
        ss.img = img.convert("RGB")  # greyscale, palette, CMYK, etc. all become plain RGB
        ss.img_id = f"{up.name}-{up.size}"  # remember which file this is
        ss.cal = []  # clear old calibration
        ss.last_click = None  # clear click memory
        ss.data = {name: [] for name in ss.data}  # old points belong to the old image, so remove them

    st.header("2 · Axes")  # section heading
    x_label = st.text_input("X axis label", "x")  # name of the x axis
    y_label = st.text_input("Y axis label", "y")  # name of the y axis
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
    x0 = a.text_input("Origin X", "0")  # x value at the origin point
    y0 = b.text_input("Origin Y", "0")  # y value at the origin point
    x1 = a.text_input("X-axis point: X", "10")  # x value at the x-axis point
    y1 = b.text_input("Y-axis point: Y", "10")  # y value at the y-axis point

    st.header("3 · Datasets")  # section heading
    active = st.selectbox("Active dataset", list(ss.data))  # choose which dataset new clicks go to
    new_name = st.text_input("New dataset name")  # name for a new dataset
    if st.button("➕ Add dataset") and new_name and new_name not in ss.data:  # add it if the name is new
        ss.data[new_name] = []  # new empty dataset
        st.rerun()  # redraw with the new dataset in the list
    if st.button("🗑️ Delete dataset") and len(ss.data) > 1:  # always keep at least one dataset
        del ss.data[active]  # remove the active dataset
        st.rerun()  # redraw without it

    width = st.slider("Image width (px)", 500, 1400, 900, 50)  # on-screen width of the image

if ss.img is None:  # no image uploaded yet
    st.info("👈 Upload an image in the sidebar to get started.")  # prompt the user
    st.stop()  # stop here; nothing else to show without an image

# ---------------- Calibration: pixel position -> data values ----------------
convert = None  # will become a function (pixel -> x, y) once calibration is valid
err = None  # message explaining what is wrong with the calibration
if len(ss.cal) < 3:  # not all three points clicked yet
    err = f"Click the {CAL_NAMES[len(ss.cal)]} on the image."
else:
    try:
        vx0, vy0, vx1, vy1 = float(x0), float(y0), float(x1), float(y1)  # text boxes -> numbers
    except ValueError:  # something was not a number
        vx0 = None  # mark as invalid
        err = "Calibration values must be numbers (e.g. 0.5 or 1e-3)."
    if vx0 is not None:  # all four values are numbers
        if (logx and min(vx0, vx1) <= 0) or (logy and min(vy0, vy1) <= 0):  # log axes need positive values
            err = "Log axes: the calibration values must be greater than 0."
        else:
            u0, u1 = (np.log10(vx0), np.log10(vx1)) if logx else (vx0, vx1)  # x values (log10 if log axis)
            v0, v1 = (np.log10(vy0), np.log10(vy1)) if logy else (vy0, vy1)  # y values (log10 if log axis)
            O = np.array(ss.cal[0])  # origin pixel position
            M = np.column_stack([np.array(ss.cal[1]) - O, np.array(ss.cal[2]) - O])  # pixel vectors along x and y axes
            if u0 == u1 or v0 == v1:  # the calibration values must differ
                err = "The origin and axis points need different values."
            elif abs(np.linalg.det(M)) < 1e-6:  # determinant ~0 means the points lie on one line
                err = "Calibration points are in a line - choose points that are not collinear."
            else:
                def convert(p):
                    """Pixel position -> (x, y) data values."""
                    a, b = np.linalg.solve(M, np.array(p) - O)  # fractions along the x and y axis vectors
                    u = u0 + a * (u1 - u0)  # linear (or log10) x value
                    v = v0 + b * (v1 - v0)  # linear (or log10) y value
                    return (10 ** u if logx else u, 10 ** v if logy else v)  # undo log10 on log axes

# ---------------- Main area: status message and buttons ----------------
if len(ss.cal) < 3:  # still calibrating
    st.info(f"**Calibration {len(ss.cal)}/3** — click the **{CAL_NAMES[len(ss.cal)]}** on the image.")
elif convert is None:  # calibration clicked but values are invalid
    st.warning(err)  # explain what is wrong
else:  # digitizing and everything is fine
    st.success(f"**Digitizing “{active}”** — click on the plot to add points.")

b1, b2, b3 = st.columns(3)  # three buttons side by side
if b1.button("↩️ Undo last click", use_container_width=True):  # undo
    if len(ss.cal) < 3:  # still calibrating: remove the last calibration point
        if ss.cal:  # only if there is one
            ss.cal.pop()  # remove it
    elif ss.data[active]:  # otherwise remove the last point of the active dataset
        ss.data[active].pop()  # remove it
if b2.button("Reset calibration", use_container_width=True):  # redo calibration
    ss.cal = []  # forget the three calibration clicks
if b3.button("Clear dataset", use_container_width=True):  # empty the active dataset
    ss.data[active] = []  # remove every point from it

# ---------------- Draw the image with markers ----------------
img = ss.img  # the loaded image
W, H = img.size  # its size in pixels
scale = width / W  # scale factor: original pixels -> displayed pixels
disp = img.resize((width, int(H * scale)))  # image resized to the display width
draw = ImageDraw.Draw(disp)  # drawing tool for the markers

for i, (name, pts) in enumerate(ss.data.items()):  # every dataset...
    for px, py in pts:  # ...every point in it
        x, y = px * scale, py * scale  # where it appears on screen
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill="white")  # white outline
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=COLORS[i % len(COLORS)])  # dataset-coloured dot

for (px, py), label in zip(ss.cal, "OXY"):  # the three calibration points
    x, y = px * scale, py * scale  # where it appears on screen
    draw.line([x - 9, y, x + 9, y], fill="black", width=2)  # horizontal bar
    draw.line([x, y - 9, x, y + 9], fill="black", width=2)  # vertical bar
    draw.text((x + 10, y - 14), label, fill="black")  # "O", "X" or "Y"

# Show it. The widget returns the position of the latest click (in displayed-image pixels).
res = streamlit_image_coordinates(disp, width=width, key=f"canvas_{ss.img_id}")

if res is not None:  # the user has clicked at some point
    click_id = (res.get("unix_time"), res["x"], res["y"])  # unique signature of this click
    if click_id != ss.last_click:  # only act if it is a NEW click (not a rerun of an old one)
        ss.last_click = click_id  # remember it
        px = res["x"] * W / res["width"]  # displayed x -> original-image x
        py = res["y"] * H / res["height"]  # displayed y -> original-image y
        if len(ss.cal) < 3:  # calibration click
            ss.cal.append((px, py))  # store this calibration point
            st.rerun()  # redraw immediately with the new marker
        elif convert is None:  # digitizing before calibration is valid
            st.warning("Finish calibration first: " + err)  # refuse the click
        else:  # a normal data click
            ss.data[active].append((px, py))  # add the point to the active dataset
            st.rerun()  # redraw immediately with the new marker

# ---------------- Data tables and CSV export ----------------
st.subheader("Digitized data")  # section heading
if convert is None:  # not calibrated yet
    st.caption("The data tables and CSV download appear here once calibration is complete.")
    st.stop()  # nothing more to show

cols = {name: [convert(p) for p in pts] for name, pts in ss.data.items()}  # dataset name -> list of (x, y)
tabs = st.tabs([f"{name} ({len(rows)})" for name, rows in cols.items()])  # one tab per dataset
for tab, rows in zip(tabs, cols.values()):  # fill each tab
    with tab:
        st.dataframe(pd.DataFrame(rows, columns=[x_label, y_label]), use_container_width=True, hide_index=True)

# CSV layout: row 1 dataset names, row 2 axis labels, then x/y values.
n = max(len(rows) for rows in cols.values())  # number of data rows = longest dataset
buf = io.StringIO()  # in-memory "file"
w = csv.writer(buf)  # CSV writer that handles quoting/commas for us
w.writerow([c for name in cols for c in (name, "")])  # row 1: dataset name over each x column
w.writerow([c for _ in cols for c in (x_label, y_label)])  # row 2: x and y labels for each dataset
for i in range(n):  # one CSV row per point index
    row = []  # values for this row
    for rows in cols.values():  # go through each dataset
        row += [f"{rows[i][0]:.8g}", f"{rows[i][1]:.8g}"] if i < len(rows) else ["", ""]  # x,y or blanks if shorter
    w.writerow(row)  # write the row

st.download_button(  # CSV download button
    "⬇️ Download CSV", buf.getvalue(), "digitized_data.csv", "text/csv",
    type="primary", disabled=n == 0,  # greyed out until there is at least one point
)

