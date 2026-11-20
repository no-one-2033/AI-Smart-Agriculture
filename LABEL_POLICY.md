# Working label policy

This is a documented working convention, not independently approved ground truth.

## The requested reporting hierarchy

| Heading | Image-classifier subcategories |
|---|---|
| Agriculture | AnnualCrop, PermanentCrop, Pasture, HerbaceousVegetation |
| Water | River, SeaLake |
| Urban | Residential, Industrial |
| Roads | Highway |
| Trees | Forest |

Keep **Other** for supported land outside these headings and **Uncertain** for model abstention. Unknown reference pixels use mask value 255 and are excluded from scoring; they are not Other.

## Cover and use must not be confused

An orchard can have tree canopy and agricultural use. A natural forest has tree canopy and forest use. A grass surface does not establish grazing, cultivation or agricultural suitability. Under the requested reporting hierarchy, Agriculture includes herbaceous vegetation: its percentage is therefore not a measurement of cultivated acreage.

For new reference annotations, store physical cover and functional use separately where evidence supports them. The current model reports one mixed heading; it does not independently predict both layers.

- Cover: tree canopy, low vegetation, water surface, artificial surface, bare surface, or unknown.
- Use: agricultural/garden use, forest, urban, transport, water, other, or unknown.
- Fine subtype: record only when supported. Annual/permanent crop distinctions need crop/season evidence; pasture needs grazing/use evidence. General traffic land is not automatically Highway. Pond is not automatically SeaLake. A building roof alone does not establish residential versus industrial use.

## Annotation rules

1. Record source, acquisition date if known, location/group ID, sensor, image dimensions and ground resolution. Leave unknown fields null rather than infer them from appearance.
2. Trace visible boundaries at native resolution. Record ambiguous boundaries and mixed pixels as unknown instead of forcing a class.
3. Do not use a prediction as a reference mask. The supplied scene currently has no reference and must not be assigned an accuracy score.
4. Review reference masks independently before approval; retain reviewer identity, date and notes. Reviewers should initially see the image/reference without model output to reduce anchoring.
5. Keep whole source scenes/locations together. Never put neighboring tiles, re-encodings or augmentations of an evaluation image into training. Exact pixel-hash protection is implemented; it does not replace geographic and near-duplicate review.
6. Lock approved references, source files and policy version. Changing labels or policy creates a new benchmark version; it must not silently alter a frozen evaluation.

## Existing public references

OpenEarthMap and GID labels are used with explicit conversions. Ambiguous OpenEarthMap canopy/rangeland pixels are ignored for functional land-use scoring. GID garden/crop/meadow labels enter the requested Agriculture grouping. Public references remain source-provided and pending independent review; their presence does not establish correctness for an unfamiliar local scene.

Native refinement now uses conservative partial supervision for ambiguous OpenEarthMap cover. Canopy pixels allow Agriculture, Urban, Trees or Other; rangeland pixels allow Agriculture or Other. A 0.25-weight set loss penalizes incompatible predictions without inventing a single functional-use reference. Unknown reference pixels remain excluded from evaluation. This changes training only; the reporting classes and the frozen reference masks remain unchanged. Resume checkpoints record this loss protocol and reject an incompatible older refinement state.
