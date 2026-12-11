# Data sources, attribution and third-party terms

The following notices apply to individual components. Project code, upstream annotations, map data, photographs, model weights and computed scores have different provenance. Preserve these notices when redistributing the corresponding materials.

## CRASAR road labels

Credit Thomas Manzini, Priyankari Perali, Raisa Karnik, Robin R. Murphy and the Center for Robot-Assisted Search and Rescue (CRASAR) for the spatially aligned road damage assessment benchmark. CRASAR publishes CRASAR-U-DROIDs under Creative Commons Attribution 4.0 International. The replay tables adapt source road labels into segment-level reference classes, link those classes to study identifiers, and report the authors’ scores, selections and aggregates. Credit CRASAR and indicate these transformations when reusing the labels. The upstream authors provide the original imagery and annotations. [CRASAR-U-DROIDs dataset and license declaration](https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs) · [Road assessment publication](https://doi.org/10.1609/aaai.v40i46.41248) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## OpenStreetMap roads

Map data © OpenStreetMap contributors, available under the Open Data Commons Open Database License (ODbL) 1.0. This attribution applies to source road identifiers and road-network derivatives in the CRASAR and Dorian evaluations. The Dorian evaluation used the road network as of 2019-09-01 UTC. The study divided roads into segments and grouped them into junction-to-junction units. The segment table retains references to the sampled ways and units. ODbL applies to OSM-derived database material. Its attribution, share-alike and access conditions apply as described in sections 4.2–4.6 when redistributing covered databases or works made from them. Separately generated flood assessments and model scores are identified in their respective columns. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) · [Geofabrik North Carolina extracts](https://download.geofabrik.de/north-america/us/north-carolina.html)

## NOAA Hurricane Dorian imagery

Credit the NOAA National Ocean Service, National Geodetic Survey, for the 2019 Hurricane Dorian emergency response imagery. The evaluation used the 2019-09-07 flight over Ocracoke and Hatteras, North Carolina. The U.S. government catalog identifies the source imagery as CC0 1.0. NOAA states the imagery was collected for emergency visual assessment and cautions against use for navigation or critical applications without an understanding of its limitations. The final road labels, agreement statistics and evaluation tables were produced by this study. The source GeoTIFFs can be obtained from NOAA. [NOAA InPort record 57856](https://www.fisheries.noaa.gov/inport/item/57856) · [Federal catalog license record](https://catalog.data.gov/dataset/2019-noaa-ngs-emergency-response-imagery-hurricane-dorian) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

## FWISD training data

Credit Kaiwen Xue and Cheng-Jie Jin for the Flood and Waterfront Infrastructure Segmentation Dataset (FWISD). Its dataset card specifies Creative Commons Attribution–NonCommercial 4.0 International. The training manifest documents a selected subset through relative file names, class-derived counts, selection strata and hash prefixes. FWISD-derived material in that manifest retains the source terms. Obtain image tiles and segmentation masks directly from the dataset authors and follow their conditions. The project reports its selection procedure and training metrics. [FWISD dataset and license declaration](https://huggingface.co/datasets/kevinxue112/FWISD) · [FWISD publication](https://doi.org/10.3390/rs18020281) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

## Software and model dependencies

The scripts import separately installed software, including NumPy, SciPy, pandas, scikit-learn, PyTorch, torchvision, Pillow, Rasterio and OpenCV where indicated. These packages retain their upstream licenses. The training functions call torchvision model constructors. Pretrained weights can have terms specific to the training data. The repository gives model identifiers, hashes or training logs for verification. Obtain any required model weights from the relevant provider under its terms. [torchvision model notice](https://github.com/pytorch/vision#pre-trained-model-license)
