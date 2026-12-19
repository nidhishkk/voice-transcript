"""Sample local reference database of common medicines for testing and normalization.

DISCLAIMER: This module contains a small, non-exhaustive sample dataset intended
for development, testing, and demonstrating normalization behavior. It must NOT be
treated as a complete clinical formulary or drug-interaction database.
"""

from __future__ import annotations

from dataclasses import dataclass

DATABASE_DISCLAIMER = (
    "Sample local medicine database for testing and basic normalization only; "
    "not an exhaustive clinical formulary."
)


@dataclass(frozen=True)
class MedicineEntry:
    """Reference entry for a medicine in the sample local database."""

    generic_name: str
    brand_names: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    asr_variations: tuple[str, ...] = ()
    lookalike_names: tuple[str, ...] = ()
    common_strengths: tuple[str, ...] = ()


SAMPLE_MEDICINE_DATABASE: tuple[MedicineEntry, ...] = (
    MedicineEntry(
        generic_name="Paracetamol",
        brand_names=("Tylenol", "Crocin", "Dolo", "Calpol", "Panadol"),
        aliases=("Acetaminophen", "APAP"),
        asr_variations=("paracetmol", "paracitamol", "paracetomol", "paracetamol"),
        common_strengths=("500 mg", "650 mg", "125 mg/5 ml", "250 mg/5 ml"),
    ),
    MedicineEntry(
        generic_name="Vitamin C",
        brand_names=("Celin", "Limcee", "Redoxon"),
        aliases=("Ascorbic Acid", "Vitamin-C"),
        asr_variations=("vitaminc", "vitamin sea"),
        common_strengths=("500 mg", "1000 mg"),
    ),
    MedicineEntry(
        generic_name="Amoxicillin",
        brand_names=("Amoxil", "Mox", "Novamox"),
        aliases=("Amoxycillin",),
        asr_variations=("amoxicilin", "amoxacillin", "amoxycilin"),
        lookalike_names=("Amoxicillin-Clavulanate", "Ampicillin"),
        common_strengths=("250 mg", "500 mg", "125 mg/5 ml", "250 mg/5 ml"),
    ),
    MedicineEntry(
        generic_name="Amoxicillin-Clavulanate",
        brand_names=("Augmentin", "Moxikind-CV", "Clavam"),
        aliases=("Co-amoxiclav", "Amoxicillin and Clavulanate"),
        asr_variations=("augmenten", "coamoxiclav"),
        lookalike_names=("Amoxicillin",),
        common_strengths=("375 mg", "625 mg", "1000 mg"),
    ),
    MedicineEntry(
        generic_name="Azithromycin",
        brand_names=("Zithromax", "Azithral", "Azee"),
        aliases=(),
        asr_variations=("azithromicin", "azithromyacin", "azithramycin"),
        lookalike_names=("Erythromycin", "Clarithromycin"),
        common_strengths=("250 mg", "500 mg", "200 mg/5 ml"),
    ),
    MedicineEntry(
        generic_name="Ibuprofen",
        brand_names=("Advil", "Motrin", "Brufen"),
        aliases=(),
        asr_variations=("ibuprofin", "ibuprophen", "ibrufen"),
        common_strengths=("200 mg", "400 mg", "600 mg", "100 mg/5 ml"),
    ),
    MedicineEntry(
        generic_name="Omeprazole",
        brand_names=("Prilosec", "Omez"),
        aliases=(),
        asr_variations=("omeprazol", "omeperazole"),
        lookalike_names=("Pantoprazole", "Esomeprazole"),
        common_strengths=("20 mg", "40 mg"),
    ),
    MedicineEntry(
        generic_name="Pantoprazole",
        brand_names=("Protonix", "Pan", "Pantocid"),
        aliases=(),
        asr_variations=("pantoprazol", "pantaprazole"),
        lookalike_names=("Omeprazole", "Rabeprazole"),
        common_strengths=("20 mg", "40 mg"),
    ),
    MedicineEntry(
        generic_name="Metformin",
        brand_names=("Glucophage", "Glycomet"),
        aliases=(),
        asr_variations=("metformine", "metforman"),
        lookalike_names=("Metronidazole",),
        common_strengths=("500 mg", "850 mg", "1000 mg"),
    ),
    MedicineEntry(
        generic_name="Metronidazole",
        brand_names=("Flagyl", "Metrogyl"),
        aliases=(),
        asr_variations=("metronidazol", "metranidazole"),
        lookalike_names=("Metformin",),
        common_strengths=("200 mg", "400 mg", "500 mg"),
    ),
    MedicineEntry(
        generic_name="Cetirizine",
        brand_names=("Zyrtec", "Cetzine", "Okacet"),
        aliases=(),
        asr_variations=("cetrizine", "cetirizin", "cetrizin"),
        lookalike_names=("Levocetirizine",),
        common_strengths=("5 mg", "10 mg"),
    ),
    MedicineEntry(
        generic_name="Atorvastatin",
        brand_names=("Lipitor", "Atorva"),
        aliases=(),
        asr_variations=("atorvastatine", "atorvastin"),
        lookalike_names=("Rosuvastatin",),
        common_strengths=("10 mg", "20 mg", "40 mg", "80 mg"),
    ),
    MedicineEntry(
        generic_name="Amlodipine",
        brand_names=("Norvasc", "Amlong", "Amlopin"),
        aliases=(),
        asr_variations=("amlodipin", "amlodepine"),
        lookalike_names=("Amiloride",),
        common_strengths=("2.5 mg", "5 mg", "10 mg"),
    ),
    MedicineEntry(
        generic_name="Salbutamol",
        brand_names=("Ventolin", "Asthalin"),
        aliases=("Albuterol",),
        asr_variations=("salbutomol", "albutarol"),
        common_strengths=("100 mcg", "2 mg", "4 mg"),
    ),
    MedicineEntry(
        generic_name="Cefixime",
        brand_names=("Suprax", "Taxim-O", "Zifi"),
        aliases=(),
        asr_variations=("cefixim", "sefixime"),
        lookalike_names=("Cefuroxime", "Cephalexin"),
        common_strengths=("100 mg", "200 mg", "400 mg"),
    ),
    MedicineEntry(
        generic_name="Cefuroxime",
        brand_names=("Ceftin", "Zinnat"),
        aliases=(),
        asr_variations=("cefuroxim", "sefuroxime"),
        lookalike_names=("Cefixime",),
        common_strengths=("250 mg", "500 mg"),
    ),
    MedicineEntry(
        generic_name="Prednisone",
        brand_names=("Deltasone",),
        aliases=(),
        asr_variations=("prednison",),
        lookalike_names=("Prednisolone",),
        common_strengths=("5 mg", "10 mg", "20 mg"),
    ),
    MedicineEntry(
        generic_name="Prednisolone",
        brand_names=("Omnacortil", "Wysolone"),
        aliases=(),
        asr_variations=("prednisolon",),
        lookalike_names=("Prednisone",),
        common_strengths=("5 mg", "10 mg", "20 mg"),
    ),
)
