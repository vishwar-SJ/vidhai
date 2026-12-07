"""Plant disease knowledge base covering all 38 PlantVillage classes."""

from __future__ import annotations

from typing import TypedDict


class DiseaseRecord(TypedDict):
    crop: str
    disease_name: str
    is_healthy: bool
    pathogen_type: str
    pathogen: str
    severity: str
    summary: str
    symptoms: list[str]
    preventive_measures: list[str]
    treatment: list[str]


def _healthy_record(crop: str) -> DiseaseRecord:
    return {
        "crop": crop,
        "disease_name": "Healthy Leaf",
        "is_healthy": True,
        "pathogen_type": "Healthy",
        "pathogen": "None detected",
        "severity": "None",
        "summary": f"The {crop.lower()} leaf shows normal pigmentation, intact margins, and no visible fungal, bacterial, viral, or pest lesions.",
        "symptoms": [
            "Uniform green coloration without chlorotic halos or necrotic spots",
            "No powdery coating, rust pustules, or water-soaked lesions",
        ],
        "preventive_measures": [
            "Maintain consistent morning drip irrigation to keep foliage dry",
            "Ensure adequate plant spacing for good airflow and sunlight penetration",
            "Monitor leaves weekly (including undersides) for early signs of pests or spots",
            "Apply balanced soil nutrition and sanitize pruning tools between plants",
        ],
        "treatment": [
            "No chemical or biological treatment needed; continue routine crop care",
        ],
    }


DISEASE_INFO: dict[str, DiseaseRecord] = {
    "Apple___Apple_scab": {
        "crop": "Apple",
        "disease_name": "Apple Scab",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Venturia inaequalis",
        "severity": "High",
        "summary": "A widespread fungal disease of apple leaves and fruit that thrives in cool, wet spring weather and can cause premature defoliation.",
        "symptoms": [
            "Olive-green to dark brown velvety spots on upper or lower leaf surfaces",
            "Lesions darken with age and may cause leaf curling, yellowing, and early leaf drop",
        ],
        "preventive_measures": [
            "Plant scab-resistant apple cultivars when establishing new orchards",
            "Rake and destroy or compost fallen autumn leaves to eliminate overwintering spores",
            "Prune canopies annually to improve air circulation and speed leaf drying",
            "Apply preventive protective sprays (e.g., captan, sulfur, or copper) from green-tip through petal fall during wet springs",
        ],
        "treatment": [
            "Remove heavily infected shoots and fallen debris around the tree base",
            "Apply labeled orchard fungicides (e.g., myclobutanil or captan) following local extension schedules",
        ],
    },
    "Apple___Black_rot": {
        "crop": "Apple",
        "disease_name": "Black Rot (Frogeye Leaf Spot)",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Botryosphaeria obtusa",
        "severity": "High",
        "summary": "A fungal infection causing characteristic 'frogeye' spots on leaves, branch cankers, and firm black fruit rot.",
        "symptoms": [
            "Small purple flecks that expand into circular brown spots with distinct purple margins ('frogeye' appearance)",
            "Severe infection leads to chlorosis and premature defoliation",
        ],
        "preventive_measures": [
            "Prune out dead wood, mummified fruit, and twig cankers during winter dormancy",
            "Burn or bury pruned infected branches away from the orchard",
            "Avoid mechanical bark injuries that allow fungal entry",
            "Control orchard insects to reduce fruit and leaf wounding",
        ],
        "treatment": [
            "Cut out visible limb cankers several inches below the necrotic margin",
            "Use recommended broad-spectrum fungicides (captan or thiophanate-methyl) during early season cover sprays",
        ],
    },
    "Apple___Cedar_apple_rust": {
        "crop": "Apple",
        "disease_name": "Cedar Apple Rust",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Gymnosporangium juniperi-virginianae",
        "severity": "Moderate",
        "summary": "A heteroecious fungal rust requiring both apple/crabapple and eastern red cedar/juniper hosts to complete its life cycle.",
        "symptoms": [
            "Bright yellow-orange spots on the upper leaf surface often bordered by a reddish halo",
            "Tiny black fungal fruiting dots in the center and tube-like projections on the leaf underside",
        ],
        "preventive_measures": [
            "Remove nearby eastern red cedar or ornamental juniper hosts within 300–500 meters where feasible",
            "Prune brown galls from nearby junipers in late winter before orange spore horns emerge",
            "Select rust-resistant apple varieties",
            "Avoid overhead irrigation during spring spore-release periods",
        ],
        "treatment": [
            "Apply protective or systemic fungicides (such as myclobutanil or mancozeb) from pink-bud stage through early summer",
        ],
    },
    "Apple___healthy": _healthy_record("Apple"),
    "Blueberry___healthy": _healthy_record("Blueberry"),
    "Cherry_(including_sour)___Powdery_mildew": {
        "crop": "Cherry",
        "disease_name": "Powdery Mildew",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Podosphaera clandestina",
        "severity": "Moderate",
        "summary": "A fungal disease producing white powdery mycelium across young cherry leaves and shoots in warm, humid conditions.",
        "symptoms": [
            "White powdery fungal patches on leaf surfaces, particularly on young terminal shoots",
            "Upward leaf curling, distortion, and stunted shoot growth",
        ],
        "preventive_measures": [
            "Prune trees to open the canopy and reduce shaded, humid pockets",
            "Avoid excessive nitrogen fertilization that triggers lush, susceptible new shoots",
            "Remove root suckers and water sprouts regularly",
            "Irrigate in the morning rather than late evening",
        ],
        "treatment": [
            "Apply wettable sulfur, potassium bicarbonate, or horticultural oil early at first sign of white patches",
            "Rotate registered fungicides to prevent resistance buildup",
        ],
    },
    "Cherry_(including_sour)___healthy": _healthy_record("Cherry"),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop": "Corn (Maize)",
        "disease_name": "Gray Leaf Spot",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Cercospora zeae-maydis",
        "severity": "High",
        "summary": "A yield-limiting foliar fungal disease of maize characterized by rectangular lesions restricted by leaf veins.",
        "symptoms": [
            "Tan to gray rectangular lesions bounded sharply by parallel leaf veins",
            "Lesions coalesce under humid weather, blighting large areas of lower and middle leaves",
        ],
        "preventive_measures": [
            "Plant corn hybrids rated resistant or tolerant to Gray Leaf Spot",
            "Rotate out of corn to non-host crops (such as soybean or small grains) for 1–2 years",
            "Incorporate or manage infected crop residue to speed decomposition",
            "Avoid excessive planting density that traps canopy humidity",
        ],
        "treatment": [
            "Apply foliar fungicides (strobilurin/triazole premixes) between VT and R1 growth stages if lesions reach the ear leaf early",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "crop": "Corn (Maize)",
        "disease_name": "Common Rust",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Puccinia sorghi",
        "severity": "Moderate",
        "summary": "A wind-borne fungal rust producing powdery cinnamon-brown pustules on both surfaces of corn leaves.",
        "symptoms": [
            "Elongated cinnamon-brown powdery pustules scattered across upper and lower leaf surfaces",
            "Pustules turn dark brown to black late in the season and cause yellowing around dense clusters",
        ],
        "preventive_measures": [
            "Grow rust-resistant sweet corn and field corn hybrids",
            "Plant early in the season so crops mature before peak summer spore arrival",
            "Scout fields regularly during cool-to-mild humid periods (16–23°C)",
        ],
        "treatment": [
            "In high-value sweet corn or seed corn, apply labeled fungicides at early pustule appearance before silking",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop": "Corn (Maize)",
        "disease_name": "Northern Corn Leaf Blight",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Exserohilum turcicum",
        "severity": "High",
        "summary": "A major foliar disease of corn recognized by long cigar-shaped grayish-green lesions that reduce photosynthetic capacity.",
        "symptoms": [
            "Long (2.5–15 cm), elliptical or cigar-shaped grayish-green to tan lesions",
            "Dark olive-gray spore masses may appear on lesions during prolonged high humidity",
        ],
        "preventive_measures": [
            "Choose corn hybrids carrying Ht resistance genes or strong polygenic resistance",
            "Rotate crops with non-cereal crops for at least one growing season",
            "Manage infested surface residue via tillage where erosion risk permits",
        ],
        "treatment": [
            "Apply foliar fungicides around tasseling (VT–R1) when disease threatens upper leaves above the ear",
        ],
    },
    "Corn_(maize)___healthy": _healthy_record("Corn (Maize)"),
    "Grape___Black_rot": {
        "crop": "Grape",
        "disease_name": "Black Rot",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Guignardia bidwellii",
        "severity": "High",
        "summary": "A destructive fungal disease of grapes that causes circular tan leaf spots and turns berries into hard black mummies.",
        "symptoms": [
            "Reddish-brown circular leaf spots with dark brown borders",
            "Tiny black pinhead-like fungal fruiting bodies (pycnidia) arranged in rings inside spots",
        ],
        "preventive_measures": [
            "Remove and destroy all mummified berries and infected tendrils during dormant pruning",
            "Train and prune vines for open canopy ventilation and sun exposure",
            "Control weeds beneath trellises to reduce moisture retention",
            "Start protective fungicide program from early shoot growth through fruit set",
        ],
        "treatment": [
            "Prune out infected clusters immediately and apply labeled grape fungicides (mancozeb, captan, or strobilurins)",
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "crop": "Grape",
        "disease_name": "Esca (Black Measles)",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Phaeomoniella chlamydospora / Phaeoacremonium spp.",
        "severity": "High",
        "summary": "A chronic grapevine trunk disease complex whose toxins produce striking 'tiger-stripe' patterns on leaves.",
        "symptoms": [
            "Interveinal yellow (white cultivars) or red-brown (red cultivars) striping called 'tiger-stripes'",
            "Necrotic leaf margins and dark spotting on grape berries",
        ],
        "preventive_measures": [
            "Make clean pruning cuts during dry weather and seal large pruning wounds promptly",
            "Avoid pruning during or right before rain events",
            "Disinfect pruning shears between vines with 70% ethanol or bleach solution",
            "Remove and burn severely affected dead trunks",
        ],
        "treatment": [
            "No curative foliar spray exists; perform remedial trunk surgery (retraining healthy basal suckers) or remove dead vines",
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop": "Grape",
        "disease_name": "Isariopsis Leaf Blight",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Pseudocercospora vitis",
        "severity": "Moderate",
        "summary": "A late-season fungal leaf spot of grapevines causing irregular reddish-brown lesions and early senescence.",
        "symptoms": [
            "Irregular dark brown to reddish spots often starting near leaf margins",
            "Yellowing surrounding coalescing lesions followed by premature leaf drop",
        ],
        "preventive_measures": [
            "Collect and destroy fallen infected leaves at the end of the season",
            "Maintain balanced vine vigor and open canopy trellising",
            "Avoid overhead sprinkler irrigation",
        ],
        "treatment": [
            "Apply copper-based or broad-spectrum vineyard fungicides according to pre-harvest intervals",
        ],
    },
    "Grape___healthy": _healthy_record("Grape"),
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop": "Orange (Citrus)",
        "disease_name": "Huanglongbing (Citrus Greening)",
        "is_healthy": False,
        "pathogen_type": "Bacterium",
        "pathogen": "Candidatus Liberibacter asiaticus",
        "severity": "Critical",
        "summary": "A devastating phloem-limited bacterial disease transmitted by the Asian citrus psyllid, causing asymmetric leaf mottling and bitter, misshapen fruit.",
        "symptoms": [
            "Asymmetric 'blotchy mottle' yellowing across the leaf blade (not symmetrical across the midrib)",
            "Thickened, leathery leaves with corky raised veins and zinc-deficiency-like chlorosis",
        ],
        "preventive_measures": [
            "Source certified disease-free nursery trees grown in insect-proof screenhouses",
            "Monitor and strictly control the Asian citrus psyllid vector (Diaphorina citri)",
            "Inspect orchards frequently and remove symptomatic trees to halt inoculum spread",
            "Never graft or transport budwood from uncertified trees",
        ],
        "treatment": [
            "There is no proven cure; immediately report suspected cases to local agricultural authorities and remove infected trees to protect surrounding groves",
        ],
    },
    "Peach___Bacterial_spot": {
        "crop": "Peach",
        "disease_name": "Bacterial Spot",
        "is_healthy": False,
        "pathogen_type": "Bacterium",
        "pathogen": "Xanthomonas arboricola pv. pruni",
        "severity": "High",
        "summary": "A bacterial infection of stone fruits causing angular water-soaked spots that drop out to leave a 'shot-hole' pattern.",
        "symptoms": [
            "Small angular water-soaked lesions that turn purple-brown to black",
            "Necrotic centers drop out, creating 'shot-hole' perforations and leaf yellowing",
        ],
        "preventive_measures": [
            "Plant bacterial-spot-resistant peach cultivars, especially on sandy or windy sites",
            "Establish windbreaks to reduce wind-blown sand abrasion that wounds leaves",
            "Maintain balanced nitrogen levels; avoid excessive succulent growth",
            "Apply dormant/delayed-dormant copper sprays before bud break",
        ],
        "treatment": [
            "Apply low-rate copper or oxytetracycline sprays strictly per label directions during early cover periods",
        ],
    },
    "Peach___healthy": _healthy_record("Peach"),
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "disease_name": "Bacterial Spot",
        "is_healthy": False,
        "pathogen_type": "Bacterium",
        "pathogen": "Xanthomonas euvesicatoria / X. perforans",
        "severity": "High",
        "summary": "A common bacterial disease of peppers favored by warm rain splash, leading to leaf spots, defoliation, and scabby fruit lesions.",
        "symptoms": [
            "Small water-soaked circular spots that turn dark brown with yellow halos",
            "Centers become thin and papery; severe infection causes rapid leaf yellowing and drop",
        ],
        "preventive_measures": [
            "Use certified pathogen-free or hot-water-treated seeds and disease-free transplants",
            "Rotate out of peppers and tomatoes for 2–3 years",
            "Use drip irrigation and plastic mulch to eliminate soil-to-leaf splash",
            "Avoid working in fields when foliage is wet",
        ],
        "treatment": [
            "Remove severely affected lower leaves or rogue early-infected seedlings",
            "Apply fixed copper combined with mancozeb (where registered) as a protectant spray",
        ],
    },
    "Pepper,_bell___healthy": _healthy_record("Bell Pepper"),
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease_name": "Early Blight",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Alternaria solani",
        "severity": "Moderate",
        "summary": "A fungal disease of older potato foliage producing characteristic concentric 'target-board' rings.",
        "symptoms": [
            "Dark brown circular or angular spots featuring concentric target-like rings",
            "Yellow halo surrounding lesions on older lower leaves first",
        ],
        "preventive_measures": [
            "Rotate potatoes with non-solanaceous crops for 2–3 years",
            "Maintain adequate nitrogen and potassium fertility to reduce plant stress",
            "Use drip irrigation instead of overhead watering",
            "Destroy volunteer potato plants and cull piles",
        ],
        "treatment": [
            "Remove infected lower foliage on small plots and apply protectant fungicides (chlorothalonil, mancozeb, or azoxystrobin)",
        ],
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "disease_name": "Late Blight",
        "is_healthy": False,
        "pathogen_type": "Oomycete",
        "pathogen": "Phytophthora infestans",
        "severity": "Critical",
        "summary": "A fast-spreading water-mold disease capable of destroying entire potato and tomato crops within days during cool, wet weather.",
        "symptoms": [
            "Large, irregular water-soaked pale green to dark brown/black blotches on leaves",
            "White cottony sporulation ring on the underside of leaves at lesion edges in humid mornings",
        ],
        "preventive_measures": [
            "Plant certified blight-free seed tubers and resistant cultivars",
            "Eliminate cull piles and volunteer potato/tomato plants early",
            "Ensure wide row spacing and good field drainage",
            "Monitor local blight forecasting alerts during cool, damp weather",
        ],
        "treatment": [
            "Immediately destroy isolated hot-spots to prevent windborne sporangia spread",
            "Apply oomycete-specific fungicides (e.g., mandipropamid, fluazinam, or cymoxanil + mancozeb) promptly",
        ],
    },
    "Potato___healthy": _healthy_record("Potato"),
    "Raspberry___healthy": _healthy_record("Raspberry"),
    "Soybean___healthy": _healthy_record("Soybean"),
    "Squash___Powdery_mildew": {
        "crop": "Squash",
        "disease_name": "Powdery Mildew",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Podosphaera xanthii",
        "severity": "Moderate",
        "summary": "A ubiquitous cucurbit fungal disease creating talcum-like white patches on both leaf surfaces and stems.",
        "symptoms": [
            "White powdery circular spots expanding to coat upper and lower leaf surfaces",
            "Infected leaves gradually turn yellow, dry out, and senesce prematurely",
        ],
        "preventive_measures": [
            "Select powdery-mildew-resistant squash varieties",
            "Space plants generously and remove weeds to promote airflow",
            "Plant in full sun and avoid excess nitrogen fertilization",
            "Remove old crop vines cleanly after harvest",
        ],
        "treatment": [
            "Spray sulfur, potassium bicarbonate, or neem/horticultural oil thoroughly onto both leaf surfaces at first sighting",
        ],
    },
    "Strawberry___Leaf_scorch": {
        "crop": "Strawberry",
        "disease_name": "Leaf Scorch",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Diplocarpon earliana",
        "severity": "Moderate",
        "summary": "A fungal foliar disease of strawberries producing numerous purplish blotches that cause leaves to appear 'scorched'.",
        "symptoms": [
            "Irregular dark purple to reddish spots scattered over the upper leaf surface",
            "Spots merge and leaf tissue between them turns reddish-brown, giving a burned appearance",
        ],
        "preventive_measures": [
            "Plant certified disease-free strawberry crowns and resistant cultivars",
            "Renovate beds after harvest and remove older infected foliage",
            "Use straw mulch and drip irrigation to minimize water splash",
            "Avoid dense matted rows that stay damp",
        ],
        "treatment": [
            "Remove severely scorched leaves and apply registered fungicides (captan or myclobutanil) during wet spring growth",
        ],
    },
    "Strawberry___healthy": _healthy_record("Strawberry"),
    "Tomato___Bacterial_spot": {
        "crop": "Tomato",
        "disease_name": "Bacterial Spot",
        "is_healthy": False,
        "pathogen_type": "Bacterium",
        "pathogen": "Xanthomonas perforans / X. vesicatoria",
        "severity": "High",
        "summary": "A bacterial infection causing greasy dark leaf spots, yellowing, and raised scabby spots on tomato fruit.",
        "symptoms": [
            "Small (<3 mm) water-soaked dark brown to black spots often with yellow halos",
            "Spots coalesce into blighted ragged areas; leaves turn yellow and drop",
        ],
        "preventive_measures": [
            "Start with hot-water-treated or certified pathogen-free seed and clean transplants",
            "Rotate tomatoes away from peppers and tomatoes for 3 years",
            "Mulch beds and water at the soil line with drip irrigation",
            "Sanitize stakes, cages, and hands before handling healthy plants",
        ],
        "treatment": [
            "Prune lower affected leaves when foliage is dry and apply copper + mancozeb preventive sprays",
        ],
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "disease_name": "Early Blight",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Alternaria linariae (A. solani)",
        "severity": "Moderate",
        "summary": "A common fungal blight starting on older bottom leaves with dark bullseye-ringed lesions.",
        "symptoms": [
            "Dark brown spots with concentric bullseye rings bounded by yellow chlorotic halos",
            "Bottom-up defoliation exposing fruit to sunscald",
        ],
        "preventive_measures": [
            "Stake or cage plants and prune lower 20–30 cm of leaves to reduce soil splash",
            "Apply organic mulch around stems and water exclusively at the base",
            "Rotate out of nightshades (tomato, potato, eggplant) for 2–3 years",
            "Maintain steady plant nutrition and avoid drought stress",
        ],
        "treatment": [
            "Remove infected lower leaves cleanly and apply chlorothalonil, copper, or Bacillus subtilis biofungicide",
        ],
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "disease_name": "Late Blight",
        "is_healthy": False,
        "pathogen_type": "Oomycete",
        "pathogen": "Phytophthora infestans",
        "severity": "Critical",
        "summary": "A rapidly destructive oomycete blight causing dark greasy blotches on tomato leaves and firm brown rot on stems and fruit.",
        "symptoms": [
            "Large irregular greenish-black water-soaked blotches expanding rapidly across leaflets",
            "Pale white fuzzy mold ring on the underside border during damp conditions",
        ],
        "preventive_measures": [
            "Plant late-blight-resistant tomato varieties",
            "Provide generous spacing and avoid overhead watering, especially in late afternoon",
            "Remove volunteer potato and tomato seedlings nearby",
            "Inspect weekly during cool, rainy spells",
        ],
        "treatment": [
            "Pull and bag severely infected plants immediately (do not compost) to save neighboring plants",
            "Apply labeled oomycete-targeted fungicides preventively to remaining healthy plants",
        ],
    },
    "Tomato___Leaf_Mold": {
        "crop": "Tomato",
        "disease_name": "Leaf Mold",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Passalora fulva (Fulvia fulva)",
        "severity": "Moderate",
        "summary": "A fungal disease common in humid greenhouses and high tunnels, producing olive-green velvety mold underneath yellow leaf spots.",
        "symptoms": [
            "Pale greenish-yellow spots on the upper leaf surface",
            "Olive-green to brownish velvety spore patches directly beneath spots on the leaf underside",
        ],
        "preventive_measures": [
            "Ventilate greenhouses and high tunnels to keep relative humidity below 85%",
            "Space plants adequately and prune suckers for airflow",
            "Water early in the day at root level",
            "Grow leaf-mold-resistant cultivars (Cf resistance genes)",
        ],
        "treatment": [
            "Remove lower infected leaves into sealed bags and apply labeled fungicides (chlorothalonil or copper) at first symptoms",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato",
        "disease_name": "Septoria Leaf Spot",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Septoria lycopersici",
        "severity": "High",
        "summary": "One of the most frequent tomato foliar diseases, creating numerous small circular spots with gray centers and tiny black specks.",
        "symptoms": [
            "Many small (1.5–3 mm) circular spots with dark brown margins and tan-to-gray centers",
            "Tiny black dot-like pycnidia visible inside the gray centers; leaves turn yellow and drop from bottom up",
        ],
        "preventive_measures": [
            "Mulch soil heavily to block rain-splashed spores from reaching lower leaves",
            "Remove crop debris completely after harvest and control solanaceous weeds (horsenettle, nightshade)",
            "Rotate crops for at least 2–3 years",
            "Disinfect cages and stakes before reuse",
        ],
        "treatment": [
            "Prune off infected lower leaves carefully and protect upper foliage with chlorothalonil, mancozeb, or copper sprays",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop": "Tomato",
        "disease_name": "Two-Spotted Spider Mite Damage",
        "is_healthy": False,
        "pathogen_type": "Mite (Pest)",
        "pathogen": "Tetranychus urticae",
        "severity": "Moderate",
        "summary": "Tiny sap-feeding arachnids that thrive in hot, dry, dusty conditions, causing fine leaf stippling, bronzing, and webbing.",
        "symptoms": [
            "Fine pale yellow or white pinprick stippling across upper leaf surfaces",
            "Bronzed, dry leaves with fine silky webbing on undersides and growing tips",
        ],
        "preventive_measures": [
            "Keep plants well-watered to reduce drought stress that favors mite outbreaks",
            "Reduce field dust near borders and avoid broad-spectrum insecticides that kill natural predatory mites",
            "Inspect leaf undersides with a 10x hand lens during hot dry weather",
        ],
        "treatment": [
            "Blast leaf undersides with water jets to dislodge mites, or apply insecticidal soap, horticultural oil, or abamectin/miticides",
            "Release predatory mites (Phytoseiulus persimilis) in greenhouse crops",
        ],
    },
    "Tomato___Target_Spot": {
        "crop": "Tomato",
        "disease_name": "Target Spot",
        "is_healthy": False,
        "pathogen_type": "Fungus",
        "pathogen": "Corynespora cassiicola",
        "severity": "Moderate",
        "summary": "A warm-weather fungal disease causing brown target-like spots on leaves and sunken dark lesions on fruit.",
        "symptoms": [
            "Small water-soaked spots enlarging into brown necrotic lesions with faint concentric rings",
            "Yellow halos around older lesions leading to lower leaf blighting",
        ],
        "preventive_measures": [
            "Improve airflow through pruning, trellising, and wide row spacing",
            "Remove crop residues promptly after harvest",
            "Avoid overhead irrigation late in the day",
        ],
        "treatment": [
            "Apply broad-spectrum protectant or systemic fungicides (azoxystrobin, chlorothalonil, or mancozeb) per local guidance",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato",
        "disease_name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "is_healthy": False,
        "pathogen_type": "Virus",
        "pathogen": "Begomovirus (transmitted by Bemisia tabaci whitefly)",
        "severity": "Critical",
        "summary": "A severe viral disease vectored by silverleaf whiteflies that stunts tomato plants and curls young leaves upward.",
        "symptoms": [
            "Severe upward cupping/curling of leaf margins with pronounced interveinal yellowing",
            "Small, thickened, crinkled leaves and stunted bushy growth with flower drop",
        ],
        "preventive_measures": [
            "Plant TYLCV-resistant tomato hybrids (Ty-1 / Ty-3 genes)",
            "Control whitefly vectors using yellow sticky traps, fine insect mesh in nurseries, and reflective silver mulches",
            "Remove nearby weed reservoirs and maintain a crop-free break between plantings",
        ],
        "treatment": [
            "Viruses cannot be cured; immediately uproot and bag symptomatic young plants to prevent whiteflies from spreading the virus",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop": "Tomato",
        "disease_name": "Tomato Mosaic Virus (ToMV)",
        "is_healthy": False,
        "pathogen_type": "Virus",
        "pathogen": "Tobamovirus (mechanically transmitted)",
        "severity": "High",
        "summary": "A highly contagious mechanically transmitted virus causing light-and-dark green mottling and fern-like leaf distortion.",
        "symptoms": [
            "Light green and dark green mosaic mottling across the leaf blade",
            "Narrowed, distorted, or fern-like leaflets and mottled fruit ripening",
        ],
        "preventive_measures": [
            "Use ToMV-resistant tomato varieties (Tm-2^2 resistance gene)",
            "Wash hands thoroughly with soap/milk and disinfect tools with 10% trisodium phosphate or dilute bleach before handling plants",
            "Prohibit tobacco use near tomato seedlings (related Tobamoviruses survive on hands)",
        ],
        "treatment": [
            "No chemical cure exists; remove and destroy infected plants carefully without brushing against healthy neighbors",
        ],
    },
    "Tomato___healthy": _healthy_record("Tomato"),
}


def get_disease_info(class_name: str) -> DiseaseRecord:
    """Return disease details for a PlantVillage class label."""
    if class_name in DISEASE_INFO:
        return DISEASE_INFO[class_name]

    parts = class_name.split("___", 1)
    crop = parts[0].replace("_", " ").strip()
    disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else class_name
    is_healthy = "healthy" in disease.lower()
    return {
        "crop": crop,
        "disease_name": "Healthy Leaf" if is_healthy else disease,
        "is_healthy": is_healthy,
        "pathogen_type": "Healthy" if is_healthy else "Unknown",
        "pathogen": "None" if is_healthy else "See agricultural extension guide",
        "severity": "None" if is_healthy else "Moderate",
        "summary": f"Detected {disease} on {crop}.",
        "symptoms": ["Visual symptoms matched trained leaf patterns."],
        "preventive_measures": [
            "Practice crop rotation, proper plant spacing, and basal watering.",
            "Remove heavily affected leaves and sanitize garden tools.",
        ],
        "treatment": [
            "Consult local agricultural extension services for crop-specific treatment."
        ],
    }
