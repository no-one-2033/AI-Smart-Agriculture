# Working label policy

## Expanded six-heading protocol

`six-land-groups-v1` adds **Bare ground** to Agriculture, Water, Urban, Roads and Trees. Its catalog subcategories are **Desert** and **Exposed soil / sand / rock**. OEM bare-ground source ID 1 directly supervises the new sixth parent output (application code 60). The source does not separate those two subcategories, so no learned subtype discrimination is claimed. The EuroSAT image classifier retains its existing ten classes; it cannot identify the new subtypes.

GID's old residual class denotes shrub cover, not bare ground, and remains an ignored reference. Rangeland remains ignored where functional use is unknown. Harvested/plowed crop fields remain Agriculture when their managed-field context is clear; visible dryness alone does not justify Bare ground or Desert. The six-output model assigns each pixel to one explicit parent category by default. There is no Other output.

The earlier five-heading protocol and its reports remain historical evidence. Comparisons across different reference vocabularies must use the same remapped references before interpreting score changes.

This is a documented working convention, not independently approved ground truth.

## The requested reporting hierarchy

| Heading | Image-classifier subcategories |
|---|---|
| Agriculture | AnnualCrop, PermanentCrop, Pasture, HerbaceousVegetation |
| Water | River, SeaLake |
| Urban | Residential, Industrial |
| Roads | Highway |
| Trees | Forest |

The current five-heading protocol has exactly Agriculture, Water, Urban, Roads and Trees as model outputs. It has no Other output. Every pixel receives a heading by default. An optional confidence threshold can leave low-confidence pixels unassigned; it must not substitute for correcting wrong predictions. Unknown reference pixels use mask value 255 and are excluded from scoring; they are not prediction categories.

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

OpenEarthMap and GID labels are used with explicit conversions. In `five-land-groups-v1`, OpenEarthMap canopy directly supervises Trees, agriculture supervises Agriculture, water supervises Water, roads supervise Roads, and developed surface/buildings supervise Urban. Bare land and rangeland are ignored in references because these annotations do not establish a requested heading. GID garden/crop/meadow labels enter Agriculture, forest enters Trees, and residual shrub labels are ignored. The five-channel model still assigns every image pixel to a requested heading; unsupported surfaces can therefore be assigned incorrectly.

Canopy is a physical-cover proxy for Trees, not proof of the Forest subtype. An orchard may still be classified as Trees. The image-level EuroSAT classifier is the only model with the ten named subtypes; no pixel-level subtype accuracy is claimed. Public references remain source-provided and pending independent review.

Historical six-heading checkpoints used ignored or partially supervised canopy, allowing Agriculture, Urban, Trees or Other. These checkpoints showed a severe forest regression on a user image. They remain available for reproducibility, but their label policy and six-class evaluation scores do not describe the new five-heading model. Frozen diagnostic references are preserved unchanged; the new protocol uses separately remapped source references and records its version.
