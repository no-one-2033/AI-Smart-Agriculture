import csv
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from train import ROOT, MODELS, RESULTS, ESA, HIERARCHY, SEGMENTATION_HIERARCHY, grouped_cover, grouped_probabilities, build_from_checkpoint, classify_single, percentages, render_overlay, segment_large

st.set_page_config(page_title='Smart Agriculture | Satellite Analysis', page_icon='🛰️', layout='wide')
st.markdown('''<style>
@font-face {font-family:AgriDisplay;src:url("app/static/Caprasimo.ttf") format("truetype");font-display:swap;font-weight:400}
@font-face {font-family:AgriBody;src:url("app/static/Quicksand.ttf") format("truetype");font-display:swap;font-weight:400 700}
.block-container {padding-top:4.2rem;max-width:1280px;padding-bottom:3rem}
.stApp {background:#f3ecd2}
[data-testid="stHeader"] {background:#f3ecd2}
body,p,label,input,button,[data-testid="stCaptionContainer"] {font-family:AgriBody,Arial,sans-serif}
h1,h2,h3 {font-family:AgriDisplay,Georgia,serif!important;font-weight:400!important;letter-spacing:-.7px}
.agri-nav {display:flex;justify-content:space-between;align-items:center;gap:16px;padding:0 4px 28px}
.agri-brand {font-family:AgriDisplay,Georgia,serif;font-size:25px;color:#181818;line-height:1.15}
.agri-brand b {color:#dc7340;font-size:34px;vertical-align:middle;margin-right:8px}
.agri-nav a {font-family:AgriBody,sans-serif;background:#ef91af;color:#181818;text-decoration:none;
 border:2px solid #181818;border-radius:99px;padding:12px 22px;box-shadow:3px 3px 0 #181818;font-weight:700;font-size:14px;white-space:nowrap}
.agri-nav a:hover {transform:translate(-1px,-1px);box-shadow:4px 4px 0 #181818;color:#181818}
.agri-hero {position:relative;text-align:center;overflow:hidden;padding:48px 25px 58px;margin:0 0 26px;isolation:isolate}
.agri-hero .eyebrow {font-family:AgriBody,sans-serif;position:relative;z-index:1;font-size:12px;letter-spacing:1.8px;font-weight:700;margin-bottom:21px;color:#181818}
.agri-hero h1 {position:relative;z-index:1;font-size:clamp(46px,6.2vw,80px);line-height:1.03;letter-spacing:-2px;
 color:#191719;margin:0;padding:0;-webkit-text-stroke:9px #fffefb;paint-order:stroke fill;
 filter:drop-shadow(1px 1px 0 #181818) drop-shadow(-1px -1px 0 #181818) drop-shadow(3px 5px 0 #18181830)}
.agri-sticker {display:inline-block;position:relative;z-index:1;font-family:AgriDisplay,Georgia,serif;
 font-size:clamp(20px,3vw,32px);color:#181818;background:#f6a51b;padding:8px 20px;margin-top:22px;
 border:2px solid #181818;border-radius:5px;transform:rotate(-3deg);box-shadow:4px 5px 0 #18181830}
.agri-hero p {position:relative;z-index:1;font-family:AgriBody,sans-serif;font-size:15px;line-height:1.6;
 max-width:490px;margin:28px auto 0;color:#292329}
.rainbow {position:absolute;width:170px;height:245px;border:2px solid #191719;
 border-radius:115px 115px 0 0;background:#f3ecd2;box-shadow:0 0 0 24px #f6a51b,0 0 0 26px #191719,
 0 0 0 50px #f3c525,0 0 0 52px #191719,0 0 0 76px #ef91af,0 0 0 78px #191719;z-index:0}
.rainbow-left {left:-180px;bottom:-155px;transform:rotate(25deg)}
.rainbow-right {right:-165px;top:-185px;transform:rotate(180deg)}
.land-legend {display:flex;flex-wrap:wrap;justify-content:center;gap:10px;margin:0 0 30px}
.land-legend span {display:inline-flex;align-items:center;gap:7px;font-family:AgriBody,sans-serif;font-size:12px;
 font-weight:700;background:#fffefb;border:1.5px solid #242024;border-radius:99px;padding:7px 13px}
.land-legend i {width:9px;height:9px;border-radius:50%;display:inline-block;border:1px solid #18181840}
[role="tablist"] {gap:12px;margin-bottom:20px;border:0;flex-wrap:wrap;overflow:visible}
[role="tab"] {background:#fffefb;border:2px solid #201b20;border-radius:99px;padding:10px 18px;
 height:auto;font-family:AgriBody,sans-serif;font-weight:700;box-shadow:2px 3px 0 #201b20;color:#201b20}
[role="tab"][aria-selected="true"] {background:#ef91af;color:#181818}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"] {display:none}
[data-testid="stFileUploaderDropzone"] {background:#fffefb;border:2px dashed #292329;border-radius:20px;padding:26px}
[data-testid="stExpander"] {border:1.5px solid #292329;border-radius:16px;background:#fffefb;box-shadow:2px 3px 0 #29232915}
.stButton button[kind="primary"] {background:#ef91af;color:#181818;border:2px solid #181818;
 border-radius:99px;min-height:46px;box-shadow:3px 4px 0 #181818;font-family:AgriBody,sans-serif;font-weight:700}
.stButton button[kind="primary"]:hover {background:#f5abc3;color:#181818;border-color:#181818;transform:translateY(-1px)}
[data-testid="stDownloadButton"] button {border:1.5px solid #292329;border-radius:12px;font-family:AgriBody,sans-serif;font-weight:700}
[data-testid="stMetric"] {padding:20px;border:2px solid #292329;border-radius:18px;background:#f8d78b;box-shadow:3px 4px 0 #292329}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {background:#f1b5cb}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {background:#c6d9b1}
[data-testid="stMetricValue"] {font-family:AgriDisplay,Georgia,serif;font-weight:400;font-size:1.75rem}
[data-testid="stImage"] img {border:2px solid #292329;border-radius:16px}
.category-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;padding-bottom:4px}
.category-card {padding:18px;border:1.5px solid #292329;border-radius:18px;background:#f8d78b;box-shadow:3px 3px 0 #292329}
.category-card:nth-child(2n) {background:#f1b5cb}.category-card:nth-child(3n) {background:#c6d9b1}
.category-card strong {display:block;font-family:AgriDisplay,Georgia,serif;font-size:20px;font-weight:400;margin-bottom:7px}
.category-card small {font-family:AgriBody,sans-serif;line-height:1.6;color:#292329}
@media(max-width:640px) {.block-container {padding-left:18px;padding-right:18px}.agri-nav {padding-bottom:12px}
 .agri-brand {font-size:19px}.agri-brand b {font-size:25px}.agri-nav a {font-size:11px;padding:9px 12px}
 .agri-hero {padding:36px 10px 42px}.agri-hero h1 {font-size:47px;-webkit-text-stroke:6px #fffefb}
 .agri-hero .eyebrow {font-size:10px;letter-spacing:1px}.rainbow {opacity:.65}.rainbow-left {left:-220px}.rainbow-right {right:-220px}
 .category-grid {grid-template-columns:1fr}.land-legend {gap:6px}.land-legend span {font-size:10px;padding:6px 9px}
 [role="tablist"] {gap:7px}[role="tab"] {font-size:11px;padding:9px 11px}}
@media(prefers-reduced-motion:reduce) {*,*:before,*:after {scroll-behavior:auto!important;transition:none!important}}
</style>
<nav class="agri-nav" aria-label="Workspace navigation">
 <div class="agri-brand"><b aria-hidden="true">✳</b>smart agriculture</div>
 <a href="#analysis-workspace">Explore your image ↗</a>
</nav>
<section class="agri-hero">
 <div class="rainbow rainbow-left" aria-hidden="true"></div><div class="rainbow rainbow-right" aria-hidden="true"></div>
 <div class="eyebrow">SATELLITE IMAGERY. A NEW PERSPECTIVE.</div>
 <h1>A fresh view<br>of your land.</h1>
 <div class="agri-sticker">Explore. Map. Understand.</div>
 <p>From the big picture to the little details.<br>Explore the land cover in your satellite images.</p>
</section>''', unsafe_allow_html=True)
LAND_COLORS = {'Agriculture':'#C2A233','Water':'#337FD3','Urban':'#D54E58',
               'Roads':'#F28C28','Trees':'#247B39','Bare ground':'#B8A78A'}
st.markdown('<div class="land-legend">' + ''.join(
    f'<span><i style="background:{color}"></i>{name}</span>' for name,color in LAND_COLORS.items()) + '</div>', unsafe_allow_html=True)


def available(kind):
    file = MODELS / 'registry.json'
    if not file.exists():
        return []
    registry = json.loads(file.read_text(encoding='utf-8'))
    valid = [v for v in reversed(registry.get(kind, [])) if (MODELS / v['file']).exists()]
    prod = registry.get('production', {}).get(kind)
    return sorted(valid, key=lambda v: v['file'] != prod)


def segmentation_label(entry):
    if entry.get('display_name') and entry.get('comparison_miou') is not None:
        detail = f"native overlap {entry['comparison_miou']:.3f}"
        if entry.get('resolution_stress_miou') is not None:
            detail += f" / reduced-detail {entry['resolution_stress_miou']:.3f}"
        return f"{entry['display_name']} | {detail}"
    source = entry.get('dataset') or ''
    label = ('Experimental land-use model' if source.startswith('snchen1230/GID-15') else
             'Broader road-aware model' if source.startswith('EVER-Z/open_earth_map') else 'Legacy Norway model')
    return f"{label} | {entry['file']} | validation mIoU {entry['score']:.3f}"


@st.cache_resource(show_spinner='Loading trained model...')
def load_model(path, modified, device_name):
    return build_from_checkpoint(path, torch.device(device_name))


def get_model(entry):
    path = MODELS / entry['file']
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, meta = load_model(str(path), path.stat().st_mtime, dev)
    if meta['task'] == 'segmentation':
        model.inference_tile = int(meta.get('inference_tile', 512 if meta.get('taxonomy') in ('openearthmap-v1', 'hierarchical-landuse-v1', 'five-land-groups-v1', 'six-land-groups-v1') else 256))
    if meta.get('quick_run'):
        st.warning('This is a small-sample training demonstration. Its predictions are not validated for practical use.')
    return model, meta, torch.device(dev)


def to_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def stat_csv(items):
    buf = io.StringIO()
    out = csv.DictWriter(buf, fieldnames=['land_type', 'percentage', 'pixels', 'color'])
    out.writeheader()
    out.writerows(items)
    return buf.getvalue().encode('utf-8-sig')


def log_event(data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / 'predictions.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'timestamp_utc': datetime.now(timezone.utc).isoformat(), **data}) + '\n')


seg_options = available('segmentation')
cls_options = available('classification')
st.markdown('<div id="analysis-workspace"></div>', unsafe_allow_html=True)
t1, t2, t3 = st.tabs(['Mixed-land map', 'Single-tile classification', 'Models & monitoring'])

with t1:
    st.subheader('Map your landscape')
    st.caption('Upload an image, analyze its land cover, then explore and download the results. This is an experimental model; water, dry fields and bare ground can still be confused.')
    if not seg_options:
        st.error('No trained segmentation model found. Run `python train.py --task segmentation` first.')
    else:
        with st.expander('Analysis settings', expanded=False):
            entry = st.selectbox('Segmentation model version', seg_options, format_func=segmentation_label)
            st.caption('Validation scores from different datasets are not directly comparable.')
            closed_set = entry.get('taxonomy') in ('five-land-groups-v1', 'six-land-groups-v1')
            alpha = st.slider('Overlay opacity', 0.1, 1.0, 0.58, 0.05)
            threshold = st.slider('Minimum pixel confidence', 0.0, 0.95, 0.0 if closed_set else 0.40, 0.05,
                                  key='pixel_confidence_' + entry['file'])
            st.caption('At zero confidence threshold, every pixel receives a category. Raising it leaves low-confidence pixels unassigned.')
            gsd = st.number_input('Original image ground resolution (metres/pixel; 0 = unknown)',
                                  min_value=0.0, max_value=10000.0, value=0.0, step=0.5)
            st.caption('Leave ground resolution at zero unless you know it. Hectare estimates require this value.')
        uploader = st.file_uploader('Upload satellite imagery', type=['png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp'], key='seg_upload')
        with st.expander('Land categories & subcategories', expanded=False):
            st.markdown('<div class="category-grid">' + ''.join(
                f'<div class="category-card" style="--land-color:{LAND_COLORS[name]}"><strong>{name}</strong><small>{" · ".join(children)}</small></div>'
                for name,children in SEGMENTATION_HIERARCHY.items()) + '</div>', unsafe_allow_html=True)
            st.caption('Subcategory names describe the hierarchy. The mixed-land model predicts parent categories; the single-tile classifier predicts its trained subtypes.')
        if uploader is None:
            st.info('Start with a clear satellite or aerial image. Your image is processed on this computer.')
        if uploader is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(io.BytesIO(uploader.getvalue()))).convert('RGB')
                original_size = image.size
                if max(image.size) > 2304:
                    image.thumbnail((2304, 2304), Image.Resampling.LANCZOS)
                    st.warning('Image resized to a maximum of 2304 pixels for memory efficiency. Percentages refer to the resized image.')
                st.image(image, caption='Uploaded image', width=450)
                if st.button('Analyze mixed land', type='primary'):
                    model, meta, device = get_model(entry)
                    t = time.perf_counter()
                    with st.spinner('Classifying image regions...'):
                        mask, confidences = segment_large(model, image, device, batch_size=5 if device.type == 'cuda' else 2)
                    elapsed = round(time.perf_counter() - t, 2)
                    st.session_state['seg_result'] = {
                        'original': image, 'mask': mask, 'conf': confidences,
                        'meta': meta, 'file': entry['file'], 'duration': elapsed,
                        'inference_protocol': 2,
                        'input_token': hashlib.sha256(uploader.getvalue()).hexdigest()
                    }
                    preview = percentages(mask, meta['class_codes'], confidences >= threshold, meta.get('taxonomy'))
                    log_event({'kind': 'segmentation', 'reporting_protocol': meta.get('taxonomy'), 'model_version': entry['file'], 'width': image.width,
                               'height': image.height, 'seconds': elapsed,
                               'mean_confidence': round(float(confidences.mean()), 4),
                               'distribution': {r['land_type']: r['percentage'] for r in preview}})
                result = st.session_state.get('seg_result')
                if result and result.get('inference_protocol') == 2 and result['file'] == entry['file'] and result['input_token'] == hashlib.sha256(uploader.getvalue()).hexdigest():
                    source = result['original']
                    overlay, color_mask, valid = render_overlay(source, result['mask'], result['meta']['class_codes'],
                                                               result['conf'], threshold, alpha)
                    values = percentages(result['mask'], result['meta']['class_codes'], valid, result['meta'].get('taxonomy'))
                    st.subheader('Analysis results')
                    major = next((v for v in values if v['land_type'] != 'Uncertain' and v['pixels'] > 0), None)
                    crop = sum(v['percentage'] for v in values if v['land_type'] in ('Cropland', 'Agriculture land', 'Agriculture'))
                    c1, c2, c3 = st.columns(3)
                    c1.metric('Largest land type', major['land_type'] if major else 'Unknown')
                    c2.metric('Agriculture pixels', f'{crop:.2f}%')
                    c3.metric('Analysis time', f"{result['duration']} s")
                    a, b = st.columns(2)
                    with a:
                        st.image(overlay, caption='Color overlay', width='stretch')
                    with b:
                        st.image(color_mask, caption='Predicted land-type mask', width='stretch')
                    st.subheader('Main land categories')
                    st.dataframe(pd.DataFrame(grouped_cover(values)), hide_index=True, width='stretch',
                                 column_config={'category':'Category', 'percentage':'Image share (%)',
                                                'available_subcategories':'Available subcategories'})
                    st.caption('Available subcategories lists the types within each category, not predicted subtypes. Percentages apply to the main category only. Use Single-tile classification for subtype predictions on an image showing one main land type.')
                    with st.expander('How to read this result'):
                        if result['meta'].get('taxonomy') == 'six-land-groups-v1':
                            st.caption('Bare ground covers exposed soil, sand and rock, including desert surfaces. The model reports the parent category; it does not separate Desert from exposed soil/sand/rock.')
                        if result['meta'].get('taxonomy') in ('hierarchical-landuse-v1', 'five-land-groups-v1', 'six-land-groups-v1'):
                            st.caption('Agriculture follows your grouping and includes herbaceous cover as well as crop/garden land. It is not all cultivated acreage.')
                            st.caption('Tree cover alone does not distinguish forest from orchard use. Image scale and sensor differences can still cause errors.')
                        if 110 not in result['meta']['class_codes']:
                            st.warning('This older model has no road label. Its output cannot identify roads.')
                    chart = px.bar(pd.DataFrame([r for r in values if r['pixels'] > 0]), y='land_type', x='percentage',
                                   orientation='h', color='land_type',
                                   color_discrete_map={r['land_type']: r['color'] for r in values}, text='percentage')
                    chart.update_traces(texttemplate='%{x:.1f}%', textposition='auto',
                                        hovertemplate='%{y}: %{x:.2f}%<extra></extra>')
                    chart.update_layout(showlegend=False, height=320, xaxis_title='Image share', yaxis_title=None,
                                        xaxis_ticksuffix='%', yaxis_autorange='reversed',
                                        margin=dict(l=0,r=20,t=10,b=10), paper_bgcolor='rgba(0,0,0,0)',
                                        plot_bgcolor='rgba(0,0,0,0)', font_color='#292329')
                    st.plotly_chart(chart, width='stretch')
                    if gsd > 0:
                        original_pixels = original_size[0] * original_size[1]
                        hectare_total = original_pixels * (gsd ** 2) / 10000
                        area_rows = [{**r, 'estimated_hectares': round(hectare_total * r['pixels'] / result['mask'].size, 3)} for r in values]
                        st.metric('Total image coverage (assuming uniform GSD)', f'{hectare_total:,.2f} ha')
                        st.dataframe(pd.DataFrame(area_rows), hide_index=True, width='stretch')
                    else:
                        st.dataframe(pd.DataFrame(values), hide_index=True, width='stretch')
                    st.subheader('Export your analysis')
                    exports = st.columns(3)
                    exports[0].download_button('Download colored overlay', to_png(overlay), 'land_overlay.png', 'image/png', width='stretch')
                    exports[1].download_button('Download predicted mask', to_png(color_mask), 'land_mask.png', 'image/png', width='stretch')
                    exports[2].download_button('Download main category percentages', pd.DataFrame(grouped_cover(values)).to_csv(index=False).encode('utf-8-sig'), 'main_categories.csv', 'text/csv', width='stretch')
                    with st.expander('Additional exports'):
                        st.download_button('Download analyzed image', to_png(source), 'analyzed_image.png', 'image/png')
                        st.download_button('Download detailed land-cover percentages', stat_csv(values), 'land_percentages.csv', 'text/csv')
                    st.info('Only land cover is predicted. A land-cover map does not establish whether soil is suitable for cultivation. Pixel shares represent area shares only when the image has uniform ground sampling resolution.')
            except Exception as exc:
                st.error(f'Unable to analyze image: {exc}')

with t2:
    st.subheader('EuroSAT 10-class classification')
    st.caption('Bare ground and its subcategories are supported only as a parent category in the six-category mixed-land model; this ten-class classifier has no bare-ground label.')
    st.caption('For a satellite tile showing one main land type. A large mixed-land scene should be analyzed in the first tab.')
    if not cls_options:
        st.error('No trained classifier found. Run `python train.py --task classification` first.')
    else:
        entry = st.selectbox('Classifier version', cls_options,
                             format_func=lambda x: f"{x['file']} | macro-F1 {x['score']:.3f}")
        uploader = st.file_uploader('Upload a tile', type=['png', 'jpg', 'jpeg', 'tif', 'tiff'], key='cls_upload')
        if uploader is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(io.BytesIO(uploader.getvalue()))).convert('RGB')
                a, b = st.columns([1, 2])
                with a:
                    st.image(image, width='stretch')
                with b:
                    if st.button('Classify tile', type='primary'):
                        model, meta, device = get_model(entry)
                        t = time.perf_counter()
                        probs = classify_single(model, image, device)
                        sec = round(time.perf_counter() - t, 2)
                        order = np.argsort(-probs)
                        st.session_state['cls_result'] = (entry['file'], [
                            {'class': meta['class_names'][int(i)], 'probability': float(probs[i])}
                            for i in order], sec, hashlib.sha256(uploader.getvalue()).hexdigest())
                        log_event({'kind': 'classification', 'model_version': entry['file'],
                                   'width': image.width, 'height': image.height, 'seconds': sec,
                                   'top_class': meta['class_names'][int(order[0])],
                                   'confidence': round(float(probs[order[0]]), 4)})
                    result = st.session_state.get('cls_result')
                    if result and result[0] == entry['file'] and result[3] == hashlib.sha256(uploader.getvalue()).hexdigest():
                        rows = result[1]
                        groups = grouped_probabilities(rows)
                        main = groups[0]
                        subtype = next(row for row in rows if row['class'] in HIERARCHY[main['category']])
                        st.metric('Main category', main['category'])
                        st.metric('Category score', f"{main['probability']*100:.1f}%")
                        st.metric('Most likely subcategory within it', subtype['class'])
                        st.dataframe(pd.DataFrame(groups), hide_index=True, width='stretch')
                        subtype_rows = [{'category': parent, 'subcategory': row['class'],
                                         'probability': row['probability']}
                                        for row in rows for parent, children in HIERARCHY.items()
                                        if row['class'] in children]
                        st.dataframe(pd.DataFrame(subtype_rows), width='stretch', hide_index=True)
            except Exception as exc:
                st.error(f'Unable to classify tile: {exc}')

with t3:
    st.subheader('Model versions')
    registry_file = MODELS / 'registry.json'
    prod = json.loads(registry_file.read_text(encoding='utf-8')).get('production', {}) if registry_file.exists() else {}
    st.write('Active production models:', prod)
    for label, entries in [('Segmentation', seg_options), ('Classification', cls_options)]:
        st.write(f'**{label}**')
        if entries:
            st.dataframe(pd.DataFrame(entries), hide_index=True, width='stretch')
        else:
            st.write('Not trained yet')
    st.subheader('Prediction monitoring')
    log = RESULTS / 'predictions.jsonl'
    if log.exists():
        records = []
        for line in log.read_text(encoding='utf-8').splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if records:
            frame = pd.DataFrame(records)
            st.metric('Requests logged locally', len(frame))
            st.metric('Average response time', f"{frame['seconds'].mean():.2f} s")
            st.dataframe(frame.tail(25).iloc[::-1], width='stretch', hide_index=True)
            st.download_button('Download prediction log', log.read_bytes(), 'predictions.jsonl', 'application/json')
    else:
        st.write('No predictions yet.')
    st.caption('Version checkpoints and predictions are stored locally. Accuracy monitoring needs newly labeled satellite images; confidence alone is not accuracy.')
