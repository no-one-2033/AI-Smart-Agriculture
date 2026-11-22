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
.block-container {padding-top: 2rem; max-width: 1250px}
[data-testid="stMetricValue"] {font-weight: 750}
</style>''', unsafe_allow_html=True)
st.title('Smart Agriculture')
st.caption('Satellite land-cover classification, mixed-land segmentation, and local model monitoring')
st.caption('Categories: ' + ' | '.join(f'{key}: {", ".join(value)}' for key, value in SEGMENTATION_HIERARCHY.items()))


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
        model.inference_tile = int(meta.get('inference_tile', 512 if meta.get('taxonomy') in ('openearthmap-v1', 'hierarchical-landuse-v1') else 256))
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
t1, t2, t3 = st.tabs(['Mixed-land map', 'Single-tile classification', 'Models & monitoring'])

with t1:
    st.subheader('Analyze land types in one image')
    st.caption('The model analyzes overlapping sections using its validated input size. Percentages are estimated image-pixel shares, not surveyed land area.')
    if not seg_options:
        st.error('No trained segmentation model found. Run `python train.py --task segmentation` first.')
    else:
        entry = st.selectbox('Segmentation model version', seg_options,
                             format_func=segmentation_label)
        st.caption('Validation scores from different datasets are not directly comparable.')
        if entry.get('quality_status') == 'experimental':
            st.caption('Independent acceptance review is pending. Reduced-detail scores use downsampled benchmark images, not this upload.')
        uploader = st.file_uploader('Upload satellite imagery', type=['png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp'], key='seg_upload')
        alpha = st.slider('Overlay opacity', 0.1, 1.0, 0.58, 0.05)
        closed_set = entry.get('taxonomy') in ('five-land-groups-v1', 'six-land-groups-v1')
        threshold = st.slider('Minimum pixel confidence', 0.0, 0.95, 0.0 if closed_set else 0.40, 0.05,
                              key='pixel_confidence_' + entry['file'])
        if closed_set:
            headings = 'Agriculture, Water, Urban, Roads, Trees and Bare ground' if entry.get('taxonomy') == 'six-land-groups-v1' else 'Agriculture, Water, Urban, Roads and Trees'
            st.caption('Assigns every pixel to ' + headings + '. Raise the confidence threshold only if you want low-confidence pixels left unassigned.')
            if entry.get('taxonomy') == 'six-land-groups-v1':
                st.caption('The map reports Bare ground as one category; it does not distinguish Desert from exposed soil, sand or rock.')
        gsd = st.number_input('Original image ground resolution (metres/pixel; 0 = unknown)',
                              min_value=0.0, max_value=10000.0, value=0.0, step=0.5)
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
                    st.subheader('Main land categories')
                    st.dataframe(pd.DataFrame(grouped_cover(values)), hide_index=True, width='stretch',
                                 column_config={'category':'Category', 'percentage':'Image share (%)',
                                                'available_subcategories':'Available subcategories'})
                    st.caption('Available subcategories lists the types within each category, not predicted subtypes. Percentages apply to the main category only. Use Single-tile classification for subtype predictions on an image showing one main land type.')
                    if result['meta'].get('taxonomy') == 'six-land-groups-v1':
                        st.caption('Bare ground covers exposed soil, sand and rock, including desert surfaces. The model reports the parent category; it does not separate Desert from exposed soil/sand/rock.')
                    if result['meta'].get('taxonomy') in ('hierarchical-landuse-v1', 'five-land-groups-v1', 'six-land-groups-v1'):
                        st.caption('Agriculture follows your grouping and includes herbaceous cover as well as crop/garden land. It is not all cultivated acreage.')
                        st.caption('Tree cover alone does not distinguish forest from orchard use. Image scale and sensor differences can still cause errors.')
                    if 110 not in result['meta']['class_codes']:
                        st.warning('This older model has no road label. Its output cannot identify roads.')
                    a, b = st.columns(2)
                    with a:
                        st.image(overlay, caption='Color overlay', width='stretch')
                    with b:
                        st.image(color_mask, caption='Predicted land-type mask', width='stretch')
                    major = next((v for v in values if v['land_type'] != 'Uncertain' and v['pixels'] > 0), None)
                    crop = sum(v['percentage'] for v in values if v['land_type'] in ('Cropland', 'Agriculture land', 'Agriculture'))
                    c1, c2, c3 = st.columns(3)
                    c1.metric('Largest land type', major['land_type'] if major else 'Unknown')
                    c2.metric('Agriculture pixels', f'{crop:.2f}%')
                    c3.metric('Analysis time', f"{result['duration']} s")
                    st.plotly_chart(px.bar(pd.DataFrame(values), x='land_type', y='percentage',
                                           color='land_type', color_discrete_map={r['land_type']: r['color'] for r in values},
                                           text='percentage'), width='stretch')
                    if gsd > 0:
                        original_pixels = original_size[0] * original_size[1]
                        hectare_total = original_pixels * (gsd ** 2) / 10000
                        area_rows = [{**r, 'estimated_hectares': round(hectare_total * r['pixels'] / result['mask'].size, 3)} for r in values]
                        st.metric('Total image coverage (assuming uniform GSD)', f'{hectare_total:,.2f} ha')
                        st.dataframe(pd.DataFrame(area_rows), hide_index=True, width='stretch')
                    else:
                        st.dataframe(pd.DataFrame(values), hide_index=True, width='stretch')
                    st.download_button('Download colored overlay', to_png(overlay), 'land_overlay.png', 'image/png')
                    st.download_button('Download analyzed image', to_png(source), 'analyzed_image.png', 'image/png')
                    st.download_button('Download predicted mask', to_png(color_mask), 'land_mask.png', 'image/png')
                    st.download_button('Download main category percentages', pd.DataFrame(grouped_cover(values)).to_csv(index=False).encode('utf-8-sig'), 'main_categories.csv', 'text/csv')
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
