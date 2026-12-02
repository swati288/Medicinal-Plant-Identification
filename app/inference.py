import os
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification

# ============================================================
# PROJECT PATHS
# ============================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)

VIT_BASE_PATH = os.path.join(
    BASE_DIR, "models", "vit", "vit-base-patch16-224-in21k"
)
CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "models",
    "vit",
    "leakage_free",
    "best_vit_medicinal_plants_leakage_free.pth"
)


# ============================================================
# CLASS NAMES - order must match the trained checkpoint
# ============================================================

CLASS_NAMES = [
    "Aloevera", "Amla", "Amruta_Balli", "Arali", "Ashoka",
    "Ashwagandha", "Avacado", "Bamboo", "Basale", "Betel",
    "Betel_Nut", "Brahmi", "Castor", "Curry_Leaf", "Doddapatre",
    "Ekka", "Ganike", "Gauva", "Geranium", "Henna",
    "Hibiscus", "Honge", "Insulin", "Jasmine", "Lemon",
    "Lemon_grass", "Mango", "Mint", "Nagadali", "Neem",
    "Nithyapushpa", "Nooni", "Pappaya", "Pepper", "Pomegranate",
    "Raktachandini", "Rose", "Sapota", "Tulasi", "Wood_sorel"
]


# ============================================================
# PLANT INFORMATION
# Educational descriptions and cautious household/traditional context.
# These entries are not medical advice or treatment instructions.
# ============================================================

PLANT_INFO = {
    "Aloevera": {
        "scientific_name": "Aloe vera",
        "description": "Aloe vera is a succulent with thick, fleshy leaves that contain a clear gel. It is widely grown in warm climates and is commonly used in cosmetic and skin-care products. The yellow latex beneath the leaf skin is different from the inner gel and can be harmful if swallowed.",
        "uses": ["Cosmetic and skin-care products", "Ornamental gardening", "Processed aloe products"],
        "home_remedies": ["For a household project, compare the clear inner gel with commercially prepared aloe products rather than preparing a medicinal dose.", "A commercially prepared, fragrance-free aloe gel may be used for ordinary skin moisturising if the label permits.", "Patch-test a cosmetic product on a small area first and stop if irritation occurs.", "Do not swallow aloe latex or use homemade aloe preparations as a treatment; ask a healthcare professional about medicinal use."],
        "safety_note": "Do not ingest aloe latex. Avoid applying plant gel to deep wounds or severe burns; seek medical care."
    },
    "Amla": {
        "scientific_name": "Phyllanthus emblica",
        "description": "Amla, also called Indian gooseberry, is a small greenish-yellow fruit with a distinctly sour taste. It is eaten in many South Asian food preparations and is also used in traditional herbal products. Food use is different from taking concentrated supplements.",
        "uses": ["Fresh fruit and cooking", "Pickles and preserves", "Traditional food and herbal products"],
        "home_remedies": ["Wash the fruit and use a small amount in an ordinary chutney or meal if it suits your diet.", "Amla can be added to a regular fruit or vegetable dish for flavour.", "Use commercially prepared food products according to their labels rather than making concentrated extracts.", "Treat amla as food, not as a cure; ask a clinician before using supplements, especially with regular medication."],
        "safety_note": "Concentrated products may interact with medicines or upset the stomach; check with a healthcare professional."
    },
    "Amruta_Balli": {
        "scientific_name": "Tinospora cordifolia",
        "description": "Amruta balli, often called guduchi or giloy, is a climbing vine used in some Ayurvedic traditions. It has heart-shaped leaves and grows on trees or supports. Herbal products made from it are not equivalent to ordinary food and have been associated with liver-injury reports.",
        "uses": ["Traditional Ayurvedic preparations", "Botanical study and identification", "Ornamental vine"],
        "home_remedies": ["Use this entry for plant identification and learning about regional traditions, not for self-treatment.", "Do not prepare a homemade decoction or juice from the vine.", "If considering a commercial product, discuss its ingredients and risks with a qualified healthcare professional first.", "Do not replace prescribed medicines with this plant or any herbal product."],
        "safety_note": "Avoid self-medication; guduchi products have been linked to liver injury."
    },
    "Arali": {
        "scientific_name": "Nerium oleander",
        "description": "Arali is an evergreen ornamental shrub with narrow leaves and showy flowers. All parts of oleander contain potent cardiac toxins, including the sap and dried plant material. It must not be used as a home remedy or consumed.",
        "uses": ["Ornamental landscaping only, with care", "Botanical education"],
        "home_remedies": ["There are no safe home remedies to recommend from this plant.", "Never eat its leaves, flowers, seeds, or other parts.", "Do not boil it for tea, apply its sap to skin, or use it in homemade preparations.", "Keep clippings away from children and pets; seek urgent poison-control or emergency advice if swallowed."],
        "safety_note": "Oleander is highly poisonous and can cause dangerous heart rhythm problems."
    },
    "Ashoka": {
        "scientific_name": "Saraca asoca",
        "description": "Ashoka is a tropical evergreen tree known for its dense foliage and clusters of orange-red flowers. It has cultural importance and appears in some traditional herbal systems. Products made from its bark or other parts should not be prepared at home for treatment.",
        "uses": ["Ornamental and cultural planting", "Botanical study", "Traditional herbal products under professional guidance"],
        "home_remedies": ["Enjoy the tree as an ornamental plant and learn to identify it accurately.", "Do not make bark tea, powders, or extracts at home.", "Use only regulated products after discussing them with a qualified healthcare professional.", "For menstrual, pregnancy-related, or other symptoms, seek medical advice rather than relying on plant preparations."],
        "safety_note": "Avoid self-prescribed herbal use, particularly during pregnancy or while taking medicines."
    },
    "Ashwagandha": {
        "scientific_name": "Withania somnifera",
        "description": "Ashwagandha is a small shrub whose roots and berries have a long history in Ayurveda. It is widely marketed in modern supplements, but evidence and product quality vary by use and preparation. It can cause side effects and interact with medicines.",
        "uses": ["Traditional herbal formulations", "Botanical and agricultural study"],
        "home_remedies": ["Use the plant for identification and educational purposes rather than preparing a root dose at home.", "Do not treat sleep, stress, or other symptoms by starting a supplement without professional advice.", "Check with a clinician or pharmacist about interactions before using a commercial product.", "Avoid self-use during pregnancy and ask a healthcare professional about liver, thyroid, or autoimmune conditions."],
        "safety_note": "Ashwagandha may cause side effects, interact with medicines, and has been linked to rare liver injury."
    },
    "Avacado": {
        "scientific_name": "Persea americana",
        "description": "Avocado is an evergreen tree that produces a creamy, nutrient-rich fruit. The ripe flesh is used in salads, spreads, and other foods. The fruit is food; leaves, seeds, and homemade extracts should not be assumed safe as remedies.",
        "uses": ["Fruit for food", "Food products", "Commercial cosmetic ingredients"],
        "home_remedies": ["Mash ripe avocado into a normal meal or spread if it is suitable for your diet.", "Use the edible flesh as a food ingredient rather than as a medical treatment.", "For skin care, prefer a labelled cosmetic product and patch-test it first.", "Do not swallow seed or leaf preparations; check for allergy if you have reacted to avocado before."],
        "safety_note": "Use the ripe flesh as food; do not prepare medicinal products from seeds or leaves."
    },
    "Bamboo": {
        "scientific_name": "Bambusoideae",
        "description": "Bamboo is a group of fast-growing grasses with jointed, often hollow stems. Different species are grown for building, crafts, gardens, and some edible shoots. Only correctly identified food species and properly prepared shoots should be eaten.",
        "uses": ["Construction and crafts", "Gardening and landscaping", "Food from suitable prepared shoots"],
        "home_remedies": ["Use bamboo shoots only when sold as food or prepared according to trusted food-safety guidance.", "Cook edible shoots thoroughly; never taste an unidentified wild shoot.", "Bamboo can be used for non-food household crafts and garden supports.", "Do not make medicinal teas from leaves or shoots based only on a plant identification result."],
        "safety_note": "Species differ; some raw bamboo shoots contain compounds that require proper processing."
    },
    "Basale": {
        "scientific_name": "Basella alba",
        "description": "Basale, or Malabar spinach, is a climbing leafy vegetable that thrives in warm, humid conditions. Its fleshy leaves and shoots are commonly cooked in South Asian dishes. It is best treated as a food plant rather than a treatment for illness.",
        "uses": ["Cooked leafy vegetable", "Soups, curries, and stews", "Home vegetable gardens"],
        "home_remedies": ["Wash the leaves well and cook them as part of a regular meal.", "Add cooked basale to a soup or dal for variety in the diet.", "Use clean gardening practices when growing the plant at home.", "Do not use the plant to treat symptoms or replace prescribed care."],
        "safety_note": "Confirm the plant identity before eating any wild-harvested leaves."
    },
    "Betel": {
        "scientific_name": "Piper betle",
        "description": "Betel is a tropical climbing vine grown for its glossy, aromatic leaves. The leaves have cultural and culinary uses in South Asia, though preparations vary widely. Betel leaf is distinct from areca nut, and combining areca nut with tobacco is especially harmful.",
        "uses": ["Cultural and ceremonial use", "Some culinary preparations", "Ornamental vine"],
        "home_remedies": ["Use the leaf as a cultural or culinary ingredient only when correctly identified and food-safe.", "Wash leaves thoroughly before any food use.", "Do not treat leaf juice or paste as a proven remedy for infection or pain.", "Avoid preparations containing areca nut or tobacco; they carry serious health risks."],
        "safety_note": "Do not chew areca nut or tobacco mixtures; they increase oral cancer risk."
    },
    "Betel_Nut": {
        "scientific_name": "Areca catechu",
        "description": "Areca palm is a tall tropical palm cultivated for its seed, commonly called areca nut or betel nut. Despite traditional and cultural use in some regions, chewing areca nut is associated with dependence and oral cancer. It is not appropriate for home-remedy use.",
        "uses": ["Commercial palm cultivation", "Cultural history and botanical study"],
        "home_remedies": ["There are no safe home remedies to recommend from areca nut.", "Do not chew the nut or prepare it as a drink or powder.", "Avoid products that combine areca nut with tobacco or other additives.", "If you currently chew it and want to stop, seek support from a healthcare professional or tobacco-cessation service."],
        "safety_note": "Areca nut is carcinogenic and can cause oral submucous fibrosis and oral cancer."
    },
    "Brahmi": {
        "scientific_name": "Bacopa monnieri",
        "description": "Brahmi is a small herb that often grows in damp or marshy places and has succulent leaves. It is used in some Ayurvedic preparations, but products vary in strength and quality. Its traditional reputation does not establish that a homemade preparation is effective or safe.",
        "uses": ["Traditional herbal products", "Aquatic or damp-ground gardening", "Botanical study"],
        "home_remedies": ["Use this page to learn about the plant rather than preparing a homemade dose.", "Do not collect plants from polluted water or roadside areas for consumption.", "Ask a healthcare professional before taking a Brahmi supplement, particularly if you take regular medicines.", "For memory, sleep, or anxiety concerns, seek appropriate health advice rather than relying on the plant alone."],
        "safety_note": "Supplements may cause digestive effects and interact with medicines; consult a professional."
    },
    "Castor": {
        "scientific_name": "Ricinus communis",
        "description": "Castor is a fast-growing plant with large palmate leaves and spiny seed capsules. Its seeds contain ricin, a highly toxic substance, while properly processed castor oil has separate commercial uses. The plant itself must never be used for homemade remedies.",
        "uses": ["Processed castor oil products", "Industrial applications", "Botanical study"],
        "home_remedies": ["There are no safe home remedies to recommend from castor seeds or leaves.", "Never eat castor beans or grind them into a powder.", "Do not prepare homemade castor oil; use only labelled products for their stated purpose.", "Keep seeds and plant waste away from children and pets; seek urgent help if any seed is swallowed."],
        "safety_note": "Castor seeds are poisonous; ingestion can be life-threatening."
    },
    "Curry_Leaf": {
        "scientific_name": "Murraya koenigii",
        "description": "Curry leaf is a small tree with aromatic compound leaves used widely in South Asian cooking. The leaves add fragrance and flavour to curries, lentils, and vegetable dishes. Culinary use should not be confused with concentrated medicinal preparations.",
        "uses": ["Cooking and seasoning", "Home gardens", "Traditional culinary practices"],
        "home_remedies": ["Add washed curry leaves to a regular cooked meal for flavour.", "Use the leaves in tempering for dal, vegetables, or soup.", "Grow the plant in a clean pot or garden and identify it before harvesting.", "Avoid concentrated extracts or using the leaves as a substitute for medical treatment."],
        "safety_note": "Use correctly identified, clean leaves as a food ingredient; medicinal doses need professional advice."
    },
    "Doddapatre": {
        "scientific_name": "Coleus amboinicus",
        "description": "Doddapatre, also known as Indian borage in some regions, is an aromatic herb with thick, soft leaves. It is used in some South Indian kitchens and household traditions. Common names can refer to different plants, so correct identification matters before any use.",
        "uses": ["Culinary flavouring in some regional dishes", "Home gardening", "Traditional household plant"],
        "home_remedies": ["Use a correctly identified leaf as a flavouring in a cooked dish if it is already part of your usual diet.", "Wash leaves well and avoid plants exposed to pesticides or roadside pollution.", "Do not give homemade leaf juice or extracts to children as a cough or cold treatment.", "For breathing difficulty, persistent cough, fever, or worsening symptoms, seek medical advice."],
        "safety_note": "Traditional use is not proof of treatment effectiveness; avoid unmeasured homemade extracts."
    },
    "Ekka": {
        "scientific_name": "Calotropis gigantea",
        "description": "Ekka, or crown flower, is a shrub with waxy leaves and clusters of pale purple or white flowers. Its milky sap can irritate skin and eyes, and parts of the plant can be toxic. It should not be used in homemade remedies or consumed.",
        "uses": ["Botanical identification", "Ornamental or cultural planting with caution"],
        "home_remedies": ["There are no safe home remedies to recommend from this plant.", "Do not ingest leaves, flowers, roots, or sap.", "Avoid touching the milky sap; wash hands after accidental contact and rinse eyes with clean water if exposed.", "Keep the plant away from children and pets and seek medical advice after exposure with symptoms."],
        "safety_note": "The latex can cause irritation and the plant can be toxic."
    },
    "Ganike": {
        "scientific_name": "Solanum americanum",
        "description": "Ganike is a common name used for a nightshade plant, but local naming can vary. Some nightshade species and unripe berries contain toxic compounds, and visual identification from a photograph is not enough to establish edibility. Do not eat or prepare this plant as a remedy.",
        "uses": ["Botanical study and identification"],
        "home_remedies": ["There are no safe home remedies to recommend from this plant.", "Do not eat the berries or leaves, even if they resemble an edible plant.", "Do not make juice, tea, or paste from a wild nightshade.", "If a child or pet eats any part, contact emergency or poison advice promptly and keep a sample/photo for identification."],
        "safety_note": "Wild nightshades can be toxic; do not consume based on an app prediction."
    },
    "Gauva": {
        "scientific_name": "Psidium guajava",
        "description": "Guava is a tropical fruit tree with fragrant flowers and green fruit that often becomes yellowish as it ripens. The fruit is eaten fresh and used in juices, chutneys, and preserves. Guava leaves also appear in traditional practices, but homemade leaf extracts are not established treatments.",
        "uses": ["Edible fruit", "Juices and food preparations", "Home fruit gardening"],
        "home_remedies": ["Wash ripe guava and enjoy it as part of an ordinary balanced diet.", "Use the fruit in a simple fruit salad or blended drink without treating it as medicine.", "Choose clean, correctly identified fruit and wash it before cutting.", "Avoid homemade leaf extracts for diarrhoea or other symptoms; seek care for persistent symptoms or dehydration."],
        "safety_note": "Fruit is a food, not a replacement for medical treatment; persistent diarrhoea needs proper assessment."
    },
    "Geranium": {
        "scientific_name": "Pelargonium",
        "description": "Geranium is a common name often used for Pelargonium plants grown for colourful flowers and scented foliage. Different species and cultivars vary, and they are mainly used as ornamentals or in fragrance products. A plant identified as geranium should not automatically be considered edible or medicinal.",
        "uses": ["Ornamental gardening", "Fragrance and cosmetic products", "Botanical study"],
        "home_remedies": ["Grow it as an ornamental plant and enjoy its flowers without consuming it.", "Use only labelled commercial cosmetic products intended for skin contact.", "Patch-test any new cosmetic product and stop if irritation develops.", "Do not make tea or essential-oil preparations from an unidentified geranium."],
        "safety_note": "Species vary; do not ingest or apply concentrated essential oils without professional guidance."
    },
    "Henna": {
        "scientific_name": "Lawsonia inermis",
        "description": "Henna is a shrub whose leaves produce a reddish-brown dye traditionally used for body art and hair colouring. The colour comes from lawsone compounds in the leaves. Commercial products labelled as black henna may contain added chemicals that can cause serious allergic reactions.",
        "uses": ["Traditional body art", "Hair dye products", "Ornamental and cultural use"],
        "home_remedies": ["Choose a reputable, ingredient-labelled henna product intended for the specific use.", "Test a small skin area as directed before a cosmetic application.", "Avoid so-called black henna or products with undisclosed ingredients.", "Do not ingest henna or apply it to broken skin; seek medical advice for swelling, blistering, or breathing symptoms."],
        "safety_note": "Black henna may contain PPD, which can cause severe skin reactions."
    },
    "Hibiscus": {
        "scientific_name": "Hibiscus rosa-sinensis",
        "description": "Hibiscus is a tropical shrub with large, colourful flowers and glossy leaves. It is widely grown as an ornamental and appears in some traditional hair-care and household preparations. Species differ, so do not assume every hibiscus is suitable for food or tea.",
        "uses": ["Ornamental gardening", "Traditional hair-care products", "Botanical study"],
        "home_remedies": ["Enjoy hibiscus as an ornamental flower and avoid eating unidentified varieties.", "For hair care, prefer a labelled cosmetic product and patch-test it first.", "Wash hands after gardening and avoid plants treated with pesticides for ornamental use.", "Do not use homemade flower or leaf extracts to treat illness."],
        "safety_note": "Only use a correctly identified species for any food use; ornamental plants may be chemically treated."
    },
    "Honge": {
        "scientific_name": "Pongamia pinnata",
        "description": "Honge, also called Indian beech or pongam, is a medium-sized tree with compound leaves and clusters of flowers. Its seeds are used in oil-related and agricultural applications, but raw plant parts and oil are not ordinary food items. It should not be used for homemade internal remedies.",
        "uses": ["Shade and roadside planting", "Agricultural and oil-related applications", "Environmental planting"],
        "home_remedies": ["Use the tree for shade or botanical learning, not as a home remedy.", "Do not eat its seeds or prepare a drink from leaves, bark, or oil.", "Avoid applying raw seed oil to skin or wounds.", "Use only products specifically approved for their labelled purpose and keep raw plant material away from children and pets."],
        "safety_note": "Do not ingest or apply unprocessed seed oil; use requires appropriate product guidance."
    },
    "Insulin": {
        "scientific_name": "Chamaecostus cuspidatus",
        "description": "The so-called insulin plant is a tropical ornamental with broad leaves arranged around the stem and orange flowers. It is discussed in some traditional practices related to blood sugar, but the name does not mean that it contains insulin or reliably controls diabetes. It must not replace prescribed diabetes care.",
        "uses": ["Ornamental gardening", "Botanical education", "Traditional plant research"],
        "home_remedies": ["Grow it as an ornamental plant and use the app only to learn about its identity.", "Do not eat leaves or prepare juice to lower blood sugar without medical supervision.", "Continue prescribed diabetes medicines and monitoring unless your clinician changes the plan.", "Ask a healthcare professional before using any supplement or plant product alongside diabetes treatment."],
        "safety_note": "Do not replace insulin or diabetes medicines with this plant; uncontrolled blood sugar can be dangerous."
    },
    "Jasmine": {
        "scientific_name": "Jasminum",
        "description": "Jasmine refers to a group of flowering shrubs and vines known for fragrant blossoms. Many types are grown for gardens, garlands, and fragrance products, but species differ. Fragrance or traditional use does not mean a plant is safe to eat or use medicinally.",
        "uses": ["Ornamental gardening", "Garlands and cultural uses", "Fragrance products"],
        "home_remedies": ["Enjoy correctly identified jasmine flowers for decoration or garlands.", "Use only labelled fragrance or cosmetic products according to directions.", "Avoid placing concentrated essential oils directly on skin or ingesting them.", "Do not prepare tea or medicine from a jasmine plant unless its species is confirmed as food-safe by a reliable source."],
        "safety_note": "Jasmine species vary; essential oils are concentrated and may irritate skin."
    },
    "Lemon": {
        "scientific_name": "Citrus limon",
        "description": "Lemon is a citrus tree grown for its acidic, fragrant fruit. Lemon juice and zest are common ingredients in food and drinks. Lemon is useful as a flavouring but does not cure infections or other illnesses, and its juice can irritate skin exposed to sunlight.",
        "uses": ["Food and beverages", "Seasoning and flavouring", "Household culinary use"],
        "home_remedies": ["Add lemon juice to water or food for flavour if acidic drinks suit you.", "Use lemon in cooking or a simple salad dressing rather than as a treatment.", "Rinse the mouth with plain water after acidic drinks and avoid brushing immediately if teeth are sensitive.", "Do not apply lemon juice to skin as a remedy; it can irritate skin and worsen sun reactions."],
        "safety_note": "Lemon juice is acidic and may aggravate reflux or dental enamel erosion; avoid direct skin application."
    },
    "Lemon_grass": {
        "scientific_name": "Cymbopogon citratus",
        "description": "Lemongrass is an aromatic grass with long, narrow leaves and a citrus-like scent. It is used as a culinary herb in several cuisines and in fragrance products. Lemongrass essential oil is much more concentrated than the food herb and should not be swallowed as a home remedy.",
        "uses": ["Culinary seasoning", "Herbal flavouring in food-safe preparations", "Fragrance products"],
        "home_remedies": ["Use a correctly identified, food-grade lemongrass stalk as a flavouring in cooking.", "Wash the stalk and use it in a normal soup or dish.", "Do not drink concentrated essential oil or apply it undiluted to skin.", "Ask a healthcare professional before using medicinal teas or supplements during pregnancy or with regular medicines."],
        "safety_note": "Do not ingest essential oil; concentrated products can be harmful."
    },
    "Mango": {
        "scientific_name": "Mangifera indica",
        "description": "Mango is a tropical evergreen tree known for its sweet, fleshy fruit. Ripe mango is eaten fresh and used in drinks, chutneys, and desserts, while unripe fruit is used in savoury dishes. Sap and peel can irritate some people, so food use should focus on properly prepared fruit.",
        "uses": ["Edible fruit", "Chutneys, drinks, and preserves", "Shade and fruit gardening"],
        "home_remedies": ["Wash and peel ripe mango before eating it as fruit.", "Use mango in an ordinary meal or snack rather than as a treatment for illness.", "Handle the sap and peel carefully if they irritate your skin.", "Do not make medicinal drinks from mango leaves, bark, or seeds without qualified advice."],
        "safety_note": "Mango sap and peel may cause contact reactions in susceptible people."
    },
    "Mint": {
        "scientific_name": "Mentha",
        "description": "Mint is a group of aromatic herbs with cooling-smelling leaves. It is widely used in chutneys, salads, drinks, and cooking. Different mint species vary, and peppermint oil is far more concentrated than fresh culinary leaves.",
        "uses": ["Culinary seasoning", "Chutneys and drinks", "Home herb gardens"],
        "home_remedies": ["Wash fresh mint and add a few leaves to food or a drink for flavour.", "Use mint in a chutney or salad as part of normal meals.", "Avoid swallowing peppermint essential oil or applying it undiluted.", "If mint worsens heartburn or reflux, stop using it and seek advice if symptoms persist."],
        "safety_note": "Mint may aggravate reflux in some people; essential oils require special care."
    },
    "Nagadali": {
        "scientific_name": "Jatropha curcas",
        "description": "Jatropha is a tropical shrub or small tree often grown for its seeds and oil. The seeds and other parts can be poisonous if swallowed, and the oil is not a food oil. It should never be used for homemade remedies.",
        "uses": ["Oil-related industrial applications", "Hedge planting", "Botanical study"],
        "home_remedies": ["There are no safe home remedies to recommend from this plant.", "Never eat its seeds or use them in a drink, powder, or paste.", "Do not apply raw Jatropha oil to skin or wounds.", "Keep seeds away from children and pets; seek urgent medical or poison advice if swallowed."],
        "safety_note": "Jatropha seeds are toxic and may cause severe gastrointestinal illness."
    },
    "Neem": {
        "scientific_name": "Azadirachta indica",
        "description": "Neem is a hardy evergreen tree whose leaves, bark, and seeds have many traditional and agricultural associations. Neem-derived ingredients are used in some labelled personal-care and pest-control products, but different preparations have different risks. Neem oil should not be swallowed.",
        "uses": ["Agricultural and garden products", "Some labelled personal-care products", "Shade and landscaping"],
        "home_remedies": ["Use only labelled neem products for their stated purpose and follow the instructions.", "Do not swallow neem oil or make a homemade concentrated extract.", "Avoid applying raw neem oil to skin, eyes, or wounds; stop using a product if irritation occurs.", "Do not use neem to treat infections or replace prescribed medicines; ask a clinician before medicinal use."],
        "safety_note": "Neem oil ingestion can be dangerous, especially for children."
    },
    "Nithyapushpa": {
        "scientific_name": "Catharanthus roseus",
        "description": "Nithyapushpa, or Madagascar periwinkle, is a flowering ornamental that produces blooms in several colours. It contains powerful alkaloids that are important in regulated pharmaceutical research, but the raw plant is poisonous. It must not be used for self-medication.",
        "uses": ["Ornamental gardening", "Pharmaceutical research under controlled conditions"],
        "home_remedies": ["Enjoy it as an ornamental plant only.", "Do not eat leaves, flowers, roots, or seeds or prepare a tea from them.", "Do not use this plant to treat diabetes, cancer, or any other illness.", "Wear gloves when handling large amounts and keep the plant away from children and pets."],
        "safety_note": "The plant contains toxic alkaloids; do not ingest or use it medicinally at home."
    },
    "Nooni": {
        "scientific_name": "Morinda citrifolia",
        "description": "Nooni, also known as noni, is a tropical shrub or small tree that produces a distinctive pale fruit with a strong odour when ripe. The fruit is used in some regional food and beverage traditions and is also sold in commercial products. Noni juice and supplements are not proven cures and may not be suitable for everyone.",
        "uses": ["Traditional food and beverage preparations", "Botanical and cultural study", "Commercial fruit products"],
        "home_remedies": ["Use this page to learn about noni and its regional history rather than treating it as medicine.", "Do not prepare concentrated homemade juice or extracts to treat symptoms.", "If trying a commercial food product, check its ingredients and use only as labelled.", "Ask a clinician before using noni products if you have liver or kidney problems or take regular medicines."],
        "safety_note": "Noni products may be unsuitable for some people, including those with kidney or liver conditions."
    },
    "Pappaya": {
        "scientific_name": "Carica papaya",
        "description": "Papaya is a tropical plant with large lobed leaves and soft orange fruit containing black seeds. Ripe fruit is eaten fresh and used in food preparations. Unripe papaya latex and leaf extracts are different from the ripe fruit and should not be treated as harmless home remedies.",
        "uses": ["Ripe fruit for food", "Food preparations", "Home fruit gardening"],
        "home_remedies": ["Wash, peel, and eat ripe papaya as an ordinary fruit if it suits your diet.", "Add ripe papaya to a fruit bowl or breakfast meal.", "Do not take papaya leaf extract or unripe papaya latex as a treatment without medical guidance.", "Avoid medicinal use during pregnancy unless a qualified clinician specifically advises it."],
        "safety_note": "Avoid unripe papaya and latex preparations during pregnancy; seek medical advice for illness."
    },
    "Pepper": {
        "scientific_name": "Piper nigrum",
        "description": "Black pepper is a climbing vine grown for its small dried fruits, which are used as a common spice. It adds pungent flavour to food in many cuisines. Culinary quantities are different from concentrated extracts or large doses intended as treatment.",
        "uses": ["Food seasoning", "Cooking and spice blends", "Commercial spice production"],
        "home_remedies": ["Use a small culinary amount of black pepper to season a regular meal.", "Add freshly ground pepper to food if you tolerate spicy ingredients.", "Do not inhale pepper powder or apply it to skin as a remedy.", "Avoid concentrated pepper supplements without professional advice, especially if you take medicines."],
        "safety_note": "Pepper may irritate the stomach or worsen reflux in some people."
    },
    "Pomegranate": {
        "scientific_name": "Punica granatum",
        "description": "Pomegranate is a shrub or small tree producing round fruits filled with juicy red arils. The arils are eaten fresh and used in drinks and cooking. The fruit can be part of a balanced diet, but extracts and peel preparations are not equivalent to eating the fruit.",
        "uses": ["Edible fruit", "Juices and cooking", "Ornamental and fruit gardening"],
        "home_remedies": ["Wash the fruit and eat the arils as a normal snack or meal ingredient.", "Add arils to a salad or yoghurt for flavour and texture.", "Prefer whole fruit over concentrated extracts when simply wanting the food.", "Ask a clinician or pharmacist before using pomegranate extracts if you take regular medication."],
        "safety_note": "Concentrated extracts may interact with medicines; fruit is not a treatment for disease."
    },
    "Raktachandini": {
        "scientific_name": "Pterocarpus santalinus",
        "description": "Raktachandini, or red sanders, is a slow-growing tree valued for its deep red heartwood. It has cultural, craft, and commercial significance and is not a common edible plant. Do not prepare wood dust, bark, or extracts as a home remedy.",
        "uses": ["Wood and craft applications where legally permitted", "Cultural and botanical study"],
        "home_remedies": ["Use this entry for botanical identification and learning about the tree.", "Do not drink wood shavings or use homemade bark or wood powders.", "Avoid applying unknown wood dust or extracts to the skin.", "Use only regulated, labelled products for their intended purpose and follow local conservation laws."],
        "safety_note": "Do not ingest or apply unverified wood powders; species identification and sourcing matter."
    },
    "Rose": {
        "scientific_name": "Rosa",
        "description": "Rose is a large group of flowering shrubs cultivated for their fragrant, colourful blooms. Rose petals are used in some foods and fragrance products when grown and prepared for that purpose. Florist flowers may carry pesticides and should not automatically be considered edible.",
        "uses": ["Ornamental gardening", "Fragrance and cosmetic products", "Food products made from food-grade petals"],
        "home_remedies": ["Enjoy roses in a garden or as decoration.", "Use only food-grade rose water or petals intended for culinary use.", "Choose labelled cosmetic rose products and stop if irritation occurs.", "Do not eat florist petals or apply homemade rose preparations to wounds or eye areas."],
        "safety_note": "Ornamental roses may be treated with pesticides; use only food-grade products for eating."
    },
    "Sapota": {
        "scientific_name": "Manilkara zapota",
        "description": "Sapota, also called chikoo, is a tropical evergreen tree with sweet brown fruit and a soft, grainy texture. The ripe fruit is eaten fresh and used in shakes and desserts. The seeds and latex are not food and should not be used in homemade remedies.",
        "uses": ["Edible ripe fruit", "Desserts and drinks", "Home fruit gardening"],
        "home_remedies": ["Eat ripe sapota as a fruit after washing and removing the seeds.", "Blend the fruit into a normal snack or dessert if it suits your diet.", "Do not chew the seeds or use the latex in homemade preparations.", "Use the fruit as food, not as a substitute for care for digestive or other symptoms."],
        "safety_note": "Remove seeds and do not ingest latex or unverified plant extracts."
    },
    "Tulasi": {
        "scientific_name": "Ocimum tenuiflorum",
        "description": "Tulasi, or holy basil, is an aromatic herb with a strong scent and cultural importance in many South Asian homes. Its leaves are used in some culinary and traditional preparations. Herbal teas and concentrated extracts can affect people differently and should not be assumed safe for everyone.",
        "uses": ["Cultural and religious use", "Home gardening", "Some culinary and traditional preparations"],
        "home_remedies": ["Grow tulasi as a home herb and learn to identify it correctly.", "If it is part of your normal food tradition, use a small amount of clean leaves as a flavouring.", "Do not rely on tulasi tea or extracts to treat fever, infection, or other illness.", "Ask a clinician before regular medicinal use, especially during pregnancy or if taking blood-thinning or blood-sugar medicines."],
        "safety_note": "Check for interactions before regular medicinal use; do not replace prescribed treatment."
    },
    "Wood_sorel": {
        "scientific_name": "Oxalis corniculata",
        "description": "Wood sorrel is a low-growing herb with clover-like leaves and small yellow flowers. Its leaves have a sour taste because Oxalis species contain oxalates. It should not be consumed in large amounts or used as a medicinal preparation, particularly by people with kidney problems.",
        "uses": ["Botanical identification", "Ground cover in some gardens", "Traditional plant-history study"],
        "home_remedies": ["Use this entry for identification rather than preparing a remedy.", "Do not make concentrated juice or tea from wood sorrel.", "Avoid eating it, especially in large amounts or if you have kidney disease or a history of kidney stones.", "Keep unidentified wild plants away from children and pets and seek medical advice after suspected ingestion with symptoms."],
        "safety_note": "Oxalates can be harmful in quantity; avoid medicinal or substantial internal use."
    }
}


# ============================================================
# CLASSIFIER
# ============================================================

class MedicinalPlantClassifier:

    def __init__(self):
        print("=" * 60)
        print("INITIALIZING MEDICINAL PLANT CLASSIFIER")
        print("=" * 60)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print("Device:", self.device)

        self._check_files()

        print("Loading image processor...")
        self.processor = ViTImageProcessor.from_pretrained(
            VIT_BASE_PATH,
            local_files_only=True
        )

        print("Creating ViT model...")
        self.model = ViTForImageClassification.from_pretrained(
            VIT_BASE_PATH,
            num_labels=len(CLASS_NAMES),
            ignore_mismatched_sizes=True,
            local_files_only=True
        )

        print("Loading trained checkpoint...")
        # Only load checkpoints that you trust. This checkpoint
        # was created by your own training workflow.
        try:
            checkpoint = torch.load(
                CHECKPOINT_PATH,
                map_location="cpu",
                weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(
                CHECKPOINT_PATH,
                map_location="cpu"
            )

        if isinstance(checkpoint, dict):
            saved_classes = checkpoint.get("class_names")
            if saved_classes is not None and list(saved_classes) != CLASS_NAMES:
                raise RuntimeError(
                    "Checkpoint class order differs from CLASS_NAMES."
                )
            state_dict = checkpoint.get(
                "model_state_dict", checkpoint
            )
        else:
            state_dict = checkpoint

        result = self.model.load_state_dict(
            state_dict,
            strict=True
        )

        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(
                "Checkpoint weights do not match the model architecture."
            )

        self.model.to(self.device)
        self.model.eval()
        self.class_names = CLASS_NAMES

        print("Model ready. Classes:", len(self.class_names))

    def _check_files(self):
        if not os.path.isdir(VIT_BASE_PATH):
            raise FileNotFoundError(
                f"ViT base model directory not found:\n{VIT_BASE_PATH}"
            )
        if not os.path.isfile(CHECKPOINT_PATH):
            raise FileNotFoundError(
                f"Trained checkpoint not found:\n{CHECKPOINT_PATH}"
            )

    def predict(self, image):
        if image is None:
            raise ValueError("No image was provided.")

        if not isinstance(image, Image.Image):
            image = Image.open(image)

        image = image.convert("RGB")

        # --------------------------------------------------
        # IMAGE PREPROCESSING
        # --------------------------------------------------

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        pixel_values = inputs["pixel_values"].to(self.device)

        # --------------------------------------------------
        # MODEL PREDICTION
        # --------------------------------------------------

        with torch.inference_mode():
            outputs = self.model(
                pixel_values=pixel_values
            )

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

        # --------------------------------------------------
        # BEST PREDICTION
        # --------------------------------------------------

        confidence, predicted_index = torch.max(
            probabilities,
            dim=0
        )

        predicted_index = int(
            predicted_index.item()
        )

        confidence_percent = float(
            confidence.item() * 100
        )

        plant_name = self.class_names[
            predicted_index
        ]

        # --------------------------------------------------
        # TOP 5 PREDICTIONS
        # --------------------------------------------------

        top_count = min(
            5,
            len(self.class_names)
        )

        top_probs, top_indices = torch.topk(
            probabilities,
            k=top_count
        )

        top_predictions = []

        for probability, index in zip(
            top_probs,
            top_indices
        ):

            predicted_plant = self.class_names[
                int(index.item())
            ]

            top_predictions.append({
                "plant": predicted_plant,
                "confidence": round(
                    float(
                        probability.item() * 100
                    ),
                    2
                )
            })

        # --------------------------------------------------
        # CONFIDENCE STATUS
        # --------------------------------------------------

        if confidence_percent >= 70:

            confidence_status = (
                "Higher model confidence"
            )

        elif confidence_percent >= 40:

            confidence_status = (
                "Moderate model confidence"
            )

        elif confidence_percent >= 20:

            confidence_status = (
                "Low model confidence"
            )

        else:

            confidence_status = (
                "Very low model confidence"
            )

        # --------------------------------------------------
        # PLANT INFORMATION
        # --------------------------------------------------

        info = PLANT_INFO.get(
            plant_name,
            {}
        )

        scientific_name = info.get(
            "scientific_name",
            "Information not available"
        )

        description = info.get(
            "description",
            "Information about this plant is currently unavailable."
        )

        uses = info.get(
            "uses",
            []
        )

        home_remedies = info.get(
            "home_remedies",
            []
        )

        # --------------------------------------------------
        # IDENTIFICATION WARNING
        # --------------------------------------------------

        identification_warning = None

        if confidence_percent < 40:

            identification_warning = (
                "The model has lower confidence in this "
                "identification. The result should be treated "
                "as a prediction and not as a confirmed "
                "plant identification."
            )

        # --------------------------------------------------
        # FINAL RESULT
        # --------------------------------------------------

        return {

            "plant_name":
                plant_name,

            "scientific_name":
                scientific_name,

            "description":
                description,

            "uses":
                uses,

            "home_remedies":
                home_remedies,

            "confidence":
                round(
                    confidence_percent,
                    2
                ),

            "confidence_status":
                confidence_status,

            "identification_warning":
                identification_warning,

            "top_predictions":
                top_predictions,

            "model":
                "Vision Transformer (ViT)"
        }
       


# ============================================================
# SINGLE MODEL INSTANCE AND PUBLIC FUNCTION
# ============================================================

classifier = MedicinalPlantClassifier()


def predict_plant(image):
    return classifier.predict(image)
