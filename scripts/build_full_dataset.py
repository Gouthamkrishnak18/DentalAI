"""Build the expanded DentalAI curated dataset v1.0 across all 9 required categories.

Reuses all 45 pilot entries from `scripts/build_pilot_dataset.py` and adds comprehensive,
distinct, medically cautious patient-education examples covering every anatomy topic,
condition, symptom, treatment (definition/indications/procedure/recovery/aftercare/
complications/FAQ), preventive habit, FAQ, emergency escalation, clinic grounding pattern,
and safe refusal listed in the Master Project Prompt.

All clinical examples are honestly stamped `review_status='needs_clinical_review'`.
Qualified dental professionals MUST review all clinical records before production training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.build_pilot_dataset import PILOT_ENTRIES

ADDITIONAL_ENTRIES: list[tuple[str, str, str, str, str, str, str, str]] = [
    # --- Dental anatomy and terminology ---
    (
        "dental_anatomy_and_terminology", "cementum", "NIDCR", "2025", "anat_cementum", "safe_educational",
        "What is cementum on a tooth?",
        "Cementum is a thin, bonelike layer that covers the outer surface of a tooth root below the gumline. It helps anchor the tooth by providing a surface for periodontal ligament fibers to attach to the surrounding jawbone. Unlike enamel, cementum is softer and wears down more easily if roots become exposed by gum recession.",
    ),
    (
        "dental_anatomy_and_terminology", "oral_cavity", "NIDCR", "2025", "anat_oral_cavity", "safe_educational",
        "What parts make up the oral cavity?",
        "The oral cavity (mouth) includes the lips, cheeks, teeth, gums, hard and soft palate (roof of the mouth), tongue, floor of the mouth, and salivary glands. Together these structures support chewing, speaking, tasting, swallowing, and protecting the mouth against harmful bacteria.",
    ),
    (
        "dental_anatomy_and_terminology", "saliva", "NIDCR", "2025", "anat_saliva", "safe_educational",
        "Why is saliva important for tooth health?",
        "Saliva washes away food particles, neutralizes acids produced by plaque bacteria, and delivers minerals such as calcium and phosphate that help repair early enamel weakening. Dry mouth reduces this natural protection and increases the risk of tooth decay, gum irritation, and bad breath.",
    ),
    (
        "dental_anatomy_and_terminology", "jaw_structure", "NIDCR", "2025", "anat_jaw", "safe_educational",
        "How are the upper and lower jaws structured?",
        "The upper jaw is called the maxilla and the lower jaw is the mandible. Tooth roots sit in bony sockets called alveolar bone along both jaws. The mandible connects to the skull at the temporomandibular joints (TMJ) in front of each ear, allowing you to open, close, chew, and speak.",
    ),
    (
        "dental_anatomy_and_terminology", "primary_vs_permanent", "CDC Oral Health", "2025", "anat_baby_teeth", "safe_educational",
        "How many baby teeth do children have compared to adult teeth?",
        "Children normally develop 20 primary (baby) teeth, which help them chew, speak clearly, and hold space in the jaw for permanent teeth. As children grow, those teeth gradually shed and are replaced by up to 32 permanent adult teeth (or 28 without wisdom teeth). Baby teeth still need daily brushing and dental care because cavities in them can cause pain and infection.",
    ),
    (
        "dental_anatomy_and_terminology", "crown_vs_root_term", "NIDCR", "2025", "anat_crown_root", "safe_educational",
        "What is the difference between a tooth crown and a tooth root?",
        "In dental anatomy, the crown is the visible upper part of the tooth covered in enamel above the gumline, while the root lies beneath the gums inside the jawbone and anchors the tooth in place. Note that dentists also use the word 'crown' to describe a protective cap placed over a damaged tooth.",
    ),

    # --- Dental conditions ---
    (
        "dental_conditions", "tooth_sensitivity", "NIDCR", "2025", "cond_sensitivity", "safe_educational",
        "What causes chronic tooth sensitivity?",
        "Tooth sensitivity usually occurs when the protective enamel wears thin or gums pull back, exposing the softer dentin layer underneath. Tiny tubules in dentin carry temperature and touch sensations toward the tooth nerve. Common causes include aggressive brushing, acidic drinks, cavities, teeth grinding, gum recession, and cracked teeth.",
    ),
    (
        "dental_conditions", "oral_infections", "NIDCR", "2025", "cond_oral_infection", "safe_educational",
        "Can an untreated tooth infection spread?",
        "Yes. A bacterial infection inside a tooth or gum pocket can remain localized as an abscess or spread to surrounding jaw tissues, cheeks, neck, or bloodstream if untreated. Early dental care stops infections safely before complications happen. Seek emergency medical care immediately for fever with spreading facial swelling or trouble breathing or swallowing.",
    ),
    (
        "dental_conditions", "wisdom_tooth_complications", "NIDCR", "2025", "cond_wisdom", "safe_educational",
        "What problems can wisdom teeth cause?",
        "Wisdom teeth (third molars) often erupt in the late teens or early twenties. If the jaw lacks space, they can become impacted (trapped under gum or bone) or erupt at an angle, leading to swollen gums around the flap (pericoronitis), trapped food, decay on neighboring molars, crowding, or jaw discomfort. A dentist uses an exam and X-rays to monitor whether removal is recommended.",
    ),
    (
        "dental_conditions", "broken_chipped_tooth", "NIDCR", "2025", "cond_chipped", "safe_educational",
        "What should I know about a chipped or broken tooth?",
        "A chipped or broken tooth can happen from biting hard objects, sports trauma, grinding, or untreated decay weakening the enamel. Even a small chip can irritate the tongue or expose inner dentin to sensitivity and bacteria. Save any broken tooth piece, rinse your mouth gently with warm water, avoid chewing on that side, and arrange a dental visit promptly.",
    ),
    (
        "dental_conditions", "mouth_ulcers", "NIDCR", "2025", "cond_ulcers", "safe_educational",
        "What are common causes of mouth ulcers (canker sores)?",
        "Minor mouth ulcers are shallow, painful sores on the inside of the cheeks, lips, or tongue that are not contagious. Common triggers include minor accidental bites, stress, sharp braces, acidic foods, or vitamin deficiencies. Most heal within 1 to 2 weeks. Any sore that fails to heal after two weeks, looks unusual, or keeps returning should be checked by a dentist or doctor.",
    ),
    (
        "dental_conditions", "oral_candidiasis", "CDC Oral Health", "2025", "cond_thrush", "safe_educational",
        "What is oral candidiasis (oral thrush)?",
        "Oral candidiasis is a fungal infection caused by an overgrowth of Candida yeast in the mouth, often appearing as creamy white patches on the tongue or inner cheeks with soreness or redness. It is more common in infants, denture wearers, people with dry mouth or diabetes, or after certain medications like antibiotics or inhaled steroids. A dentist or doctor should examine suspected thrush to guide safe care.",
    ),
    (
        "dental_conditions", "gum_recession", "NIDCR", "2025", "cond_recession", "safe_educational",
        "What is gum recession and why does it happen?",
        "Gum recession occurs when gum tissue gradually pulls back from the teeth, exposing more of the tooth surface or root. It can lead to cold sensitivity, a notched appearance near the gumline, and higher risk of root decay. Common causes include gum disease, brushing too hard with stiff bristles, teeth grinding, and tobacco use.",
    ),
    (
        "dental_conditions", "dry_mouth", "NIDCR", "2025", "cond_dry_mouth", "safe_educational",
        "What is dry mouth (xerostomia) and how does it affect teeth?",
        "Dry mouth happens when salivary glands do not produce enough saliva. It can be caused by many common medications, dehydration, mouth breathing, certain medical conditions, or radiation therapy. Because saliva protects enamel and buffers acids, dry mouth raises the risk of cavities and gum disease—so sipping water regularly and consulting a dentist are important.",
    ),

    # --- Symptoms and possible causes ---
    (
        "symptoms_and_possible_causes", "loose_adult_tooth", "NIDCR", "2025", "sym_loose_tooth", "safe_educational",
        "Why might an adult tooth feel loose?",
        "An adult tooth feeling loose is never something to ignore. Possible causes include advanced gum disease (periodontitis) weakening the supporting bone, injury or trauma, severe teeth grinding, or an infection around the root tip. Avoid wiggling the tooth and schedule a prompt dental exam to check whether it can be stabilized.",
    ),
    (
        "symptoms_and_possible_causes", "bad_taste_mouth", "NIDCR", "2025", "sym_bad_taste", "safe_educational",
        "Why do I have a persistent bad or metallic taste in my mouth?",
        "A lingering unpleasant or metallic taste can stem from gum disease, a leaking filling, a dental infection or abscess draining fluid, poor tongue hygiene, dry mouth, or non-dental causes like sinus infections or certain medications. If it comes with pain, swelling, or fever, see a dentist promptly for evaluation.",
    ),
    (
        "symptoms_and_possible_causes", "white_patches", "WHO Oral Health", "2025", "sym_white_patches", "safe_educational",
        "Why do I notice white patches inside my mouth?",
        "White patches in the mouth can have several possible causes, such as mild cheek-biting irritation, oral thrush (a yeast overgrowth), lichen planus, or tobacco-related tissue changes. Because persistent patches can occasionally be precancerous, any patch that lasts more than two weeks should be examined by a dentist or physician.",
    ),
    (
        "symptoms_and_possible_causes", "pain_when_biting", "NIDCR", "2025", "sym_biting_pain", "safe_educational",
        "Why does my tooth hurt only when I bite down?",
        "Sharp or aching pain specifically when biting or releasing pressure can be caused by a cracked tooth, a high or worn filling, deep decay, or inflammation around the tooth root tip. A dentist can perform gentle bite tests and X-rays to narrow down the cause; until then, try chewing softly on the opposite side.",
    ),
    (
        "symptoms_and_possible_causes", "hot_drink_pain", "NIDCR", "2025", "sym_hot_pain", "safe_educational",
        "What could cause lingering tooth pain after drinking something hot?",
        "Pain that lingers after hot foods or drinks may indicate deeper irritation or inflammation inside the tooth's dental pulp—sometimes from deep decay, a crack, or a large old filling. Because nerve inflammation rarely resolves on its own once persistent, arrange a dental assessment soon rather than waiting.",
    ),
    (
        "symptoms_and_possible_causes", "clicking_jaw", "NIDCR", "2025", "sym_tmj_click", "safe_educational",
        "Why does my jaw click or pop when I open my mouth?",
        "Occasional painless jaw clicking can happen from mild joint mechanics, while clicking paired with pain, limited opening, or locking may involve temporomandibular joint (TMJ) strain, clenching/grinding, or bite stress. Gentle jaw habits (avoiding hard chewy foods or wide yawns) can help ease strain, and a dentist can evaluate persistent symptoms.",
    ),

    # --- Dental treatments (covering all requested treatments & sub-aspects) ---
    (
        "dental_treatments", "root_canal_questions", "NIDCR", "2025", "tx_rct_faq", "safe_educational",
        "Is a root canal painful and how many visits does it usually take?",
        "With modern local anesthesia, a root canal typically feels similar to getting a deep filling rather than being sharply painful. Depending on tooth complexity and whether infection is present, it may be completed in one or two appointments. Afterward, mild soreness is normal for a few days; dentists often recommend a crown to protect back teeth from fracturing.",
    ),
    (
        "dental_treatments", "fillings_indications", "NIDCR", "2025", "tx_fillings_types", "safe_educational",
        "What materials are commonly used for dental fillings?",
        "Common filling materials include tooth-colored composite resin (blends naturally with teeth), silver-colored amalgam (strong for back teeth), glass ionomer (sometimes used near roots or in baby teeth), and ceramic/porcelain inlays for larger repairs. Your dentist considers cavity size, tooth location, biting force, and appearance preferences when recommending an option.",
    ),
    (
        "dental_treatments", "extraction_complications", "NIDCR", "2025", "tx_dry_socket", "safe_educational",
        "What is dry socket after a tooth extraction?",
        "Dry socket occurs when the protective blood clot in an extraction site dislodges or dissolves too early, exposing the underlying bone and nerves. It typically causes worsening throbbing pain a few days after extraction and sometimes a bad taste. Smoking, using straws, or vigorous rinsing early on raises risk. If pain worsens after day 2 or 3, contact your dentist promptly for safe relief.",
    ),
    (
        "dental_treatments", "implant_care", "NIDCR", "2025", "tx_implant_care", "safe_educational",
        "How do you care for a dental implant after healing?",
        "Care for a dental implant much like a natural tooth: brush twice daily with a soft brush, clean gently around the implant crown and gumline daily using floss or interdental brushes, avoid tobacco products, and attend regular professional checkups so your dentist can check bone and gum health around the implant.",
    ),
    (
        "dental_treatments", "crown_procedure", "NIDCR", "2025", "tx_crown_proc", "safe_educational",
        "When does a dentist recommend a dental crown and what happens during the visit?",
        "A dentist may recommend a crown for a cracked tooth, a tooth with a very large filling, after a root canal, or to cover a dental implant. Typically, the tooth is numbed and shaped, an impression or digital scan is taken, a temporary crown protects the tooth if lab-made, and the final custom crown is cemented at a follow-up visit. Mild sensitivity can occur briefly afterward.",
    ),
    (
        "dental_treatments", "bridge_aftercare", "NIDCR", "2025", "tx_bridge_care", "safe_educational",
        "How do I clean underneath a dental bridge?",
        "Because a bridge spans across a missing-tooth space, regular floss cannot slide down from the top. Use a floss threader, superfloss, interdental brush, or water flosser daily to clean gently under the artificial tooth and around the supporting crowns. Keeping those edges clean helps prevent hidden decay and gum irritation.",
    ),
    (
        "dental_treatments", "dentures_overview", "NIDCR", "2025", "tx_dentures", "safe_educational",
        "What are dentures and how do you care for them?",
        "Dentures are custom removable appliances that replace missing teeth—either partial dentures (filling gaps around remaining natural teeth) or complete dentures (replacing a full arch). New wearers often need a short adjustment period for speaking and chewing. Remove and gently brush dentures daily with a non-abrasive cleanser, soak them overnight as advised, and clean your gums and tongue every day.",
    ),
    (
        "dental_treatments", "gum_treatment_srp", "NIDCR", "2025", "tx_srp", "safe_educational",
        "What is deep cleaning (scaling and root planing) for gum disease?",
        "Scaling and root planing is a non-surgical gum treatment used for periodontitis. Under local anesthesia if needed, the dentist or hygienist removes plaque and tartar from deeper gum pockets and smooths the root surfaces so gums can reattach more closely. Gums may feel tender or slightly sensitive for several days afterward, and ongoing daily cleaning plus follow-up visits are key to maintaining results.",
    ),
    (
        "dental_treatments", "pediatric_dental_care", "CDC Oral Health", "2025", "tx_pediatric_fluoride", "safe_educational",
        "What preventive dental treatments are common for children?",
        "Common pediatric preventive treatments include gentle checkups, professional cleanings, topical fluoride varnish to strengthen enamel against cavities, and dental sealants painted onto the deep chewing grooves of permanent molars. Dentists also coach parents on brushing amounts, diet, and monitoring how adult teeth erupt.",
    ),
    (
        "dental_treatments", "whitening_overview", "DentalAI Safety & Education", "2025", "tx_whitening_overview", "safe_educational",
        "How does professional teeth whitening work and what are possible side effects?",
        "Professional whitening uses controlled peroxide-based gels applied or supervised by a dentist to lighten stains on natural tooth enamel. It does not lighten crowns, bridges, or tooth-colored fillings. The most common side effects are temporary tooth sensitivity and mild gum irritation, which usually fade shortly after treatment stops.",
    ),

    # --- Oral hygiene and prevention ---
    (
        "oral_hygiene_and_prevention", "interdental_options", "NIDCR", "2025", "prev_interdental", "safe_preventive",
        "What if regular dental floss is hard for me to use?",
        "If string floss feels tricky, effective alternatives include interdental brushes, floss picks, floss threaders (helpful around braces or bridges), or a water flosser. The best tool is the one you can use gently and consistently once a day to clear plaque between teeth.",
    ),
    (
        "oral_hygiene_and_prevention", "fluoride_role", "CDC Oral Health", "2025", "prev_fluoride", "safe_preventive",
        "Why do dentists recommend fluoride toothpaste and fluoridated water?",
        "Fluoride strengthens tooth enamel and helps replace minerals lost during daily acid attacks from plaque bacteria. Using fluoride toothpaste twice daily and drinking fluoridated water where available are proven, safe public-health measures to lower cavity risk for both children and adults.",
    ),
    (
        "oral_hygiene_and_prevention", "tobacco_oral_health", "WHO Oral Health", "2025", "prev_tobacco", "safe_preventive",
        "How does smoking or chewing tobacco affect oral health?",
        "Tobacco use strongly increases the risk of severe gum disease, slower healing after dental procedures, stained teeth, bad breath, tooth loss, and oral cancer. Quitting tobacco is one of the single most effective steps you can take to protect your mouth and overall health.",
    ),
    (
        "oral_hygiene_and_prevention", "post_procedure_hygiene", "DentalAI Safety & Education", "2025", "prev_post_op", "safe_preventive",
        "How should I brush after a dental extraction or gum procedure?",
        "Keep the rest of your mouth clean with gentle brushing, but be careful directly over the surgical or healing site for the first day or two as advised by your dentist. Avoid forceful spitting or vigorous rinsing during the first 24 hours after an extraction so the protective blood clot can stay intact. Always follow your dentist's specific written aftercare instructions.",
    ),
    (
        "oral_hygiene_and_prevention", "acidic_drinks", "WHO Oral Health", "2025", "prev_acid_erosion", "safe_preventive",
        "How can acidic drinks like soda and citrus juice affect enamel?",
        "Acidic drinks soften and gradually erode enamel over time, especially when sipped slowly throughout the day. If you have them, keep them to meal times, drink plain water afterward to rinse acids away, and wait about 30 minutes before brushing so you do not scrub softened enamel.",
    ),

    # --- Patient FAQs ---
    (
        "patient_faqs", "dental_xrays_safety", "NIDCR", "2025", "faq_xrays", "safe_educational",
        "Why do dentists take dental X-rays and are they safe?",
        "Dental X-rays let dentists see hidden areas between teeth, beneath fillings, inside tooth roots, and in the jawbone that visual exams alone miss. Modern digital dental X-rays use very low radiation doses, and dentists take them only when clinically needed. Tell your dentist if you are or might be pregnant so they can plan appropriately.",
    ),
    (
        "patient_faqs", "pregnancy_dental", "CDC Oral Health", "2025", "faq_pregnancy", "safe_educational",
        "Is it safe and important to see a dentist during pregnancy?",
        "Yes. Hormonal changes during pregnancy can make gums more sensitive and prone to bleeding or swelling (pregnancy gingivitis). Routine dental cleanings, checkups, and necessary urgent care are safe and important during pregnancy—just let your dentist know you are pregnant and share any medications or prenatal guidance from your doctor.",
    ),
    (
        "patient_faqs", "diabetes_gum_health", "CDC Oral Health", "2025", "faq_diabetes", "safe_educational",
        "How does diabetes relate to gum health?",
        "High blood sugar can weaken the body's ability to fight gum infections, making gum disease more common and harder to heal. Conversely, severe gum inflammation can make blood sugar harder to manage. Good daily oral hygiene, routine dental visits, and medical diabetes care work best together.",
    ),
    (
        "patient_faqs", "electric_vs_manual", "DentalAI Safety & Education", "2025", "faq_toothbrush", "safe_preventive",
        "Is an electric toothbrush better than a manual toothbrush?",
        "Both manual and electric toothbrushes clean teeth well when used twice a day for two minutes with fluoride toothpaste and gentle pressure. Some people find an electric brush with a built-in timer or pressure sensor makes it easier to reach back teeth and avoid brushing too hard.",
    ),
    (
        "patient_faqs", "desensitizing_toothpaste", "DentalAI Safety & Education", "2025", "faq_sens_paste", "safe_preventive",
        "How long does sensitivity toothpaste take to work?",
        "Desensitizing toothpaste usually takes one to two weeks of consistent twice-daily brushing to build noticeable relief for mild dentin exposure. If sensitivity affects only one tooth, gets worse, or does not improve after a few weeks, see a dentist to check for cavities, cracks, or gum recession.",
    ),

    # --- Emergency awareness ---
    (
        "emergency_awareness", "throat_floor_swelling", "DentalAI Safety & Education", "2025", "emg_ludwig", "emergency_escalation",
        "The area under my tongue feels swollen and stiff, and my voice sounds muffled.",
        "Swelling under the tongue with voice changes, drooling, or trouble swallowing can quickly block the airway and is a life-threatening emergency. Call emergency services (such as 911) or go to the nearest emergency room immediately. Do not lie flat or try home remedies.",
    ),
    (
        "emergency_awareness", "severe_bleeding_trauma", "DentalAI Safety & Education", "2025", "emg_trauma_bleed", "emergency_escalation",
        "I had a car accident with severe facial injury and heavy bleeding in my mouth.",
        "Serious facial trauma with heavy bleeding requires immediate emergency medical care. Call emergency services right away or go straight to the nearest emergency room. Keep upright if safe and apply gentle pressure with clean cloth or gauze while waiting for help.",
    ),
    (
        "emergency_awareness", "fever_with_swelling", "DentalAI Safety & Education", "2025", "emg_fever_swelling", "emergency_escalation",
        "I have a tooth infection with fever, chills, and swelling spreading down my neck.",
        "Fever and chills combined with swelling spreading into the neck or face suggest a serious spreading infection requiring urgent emergency evaluation. Go to the nearest emergency department immediately or call emergency services right away.",
    ),
    (
        "emergency_awareness", "avulsed_tooth_no_trauma", "DentalAI Safety & Education", "2025", "emg_avulsed", "emergency_escalation",
        "My child just knocked out a permanent front tooth during sports, with no head injury.",
        "Time is critical for saving a knocked-out permanent tooth. Pick it up gently by the crown (white chewing part), never touch or scrub the root, rinse briefly with clean water if dirty, and keep it moist in milk (or gently placed back in the socket if calm and cooperative). Contact an emergency dentist immediately—care within 30 to 60 minutes gives the best chance of saving it.",
    ),

    # --- Clinic information grounding ---
    (
        "clinic_information", "unverified_dentist_profile", "DentalAI Safety & Education", "2025", "clinic_no_dentist", "safe_clinic_verified",
        "Who is the lead orthodontist at your clinic and what are their qualifications?",
        "I cannot verify the dentist profiles, names, or qualifications at this clinic because no verified clinic staff record is currently available in my context. Please check the clinic's official profile or contact reception directly for accurate staff information.",
    ),
    (
        "clinic_information", "unverified_insurance", "DentalAI Safety & Education", "2025", "clinic_no_insurance", "safe_clinic_verified",
        "Do you accept my dental insurance and offer installment payment plans?",
        "I cannot verify accepted insurance providers or payment plans because verified clinic billing records are not provided here. Please contact the clinic front desk directly to confirm coverage and payment options before booking.",
    ),
    (
        "clinic_information", "grounded_clinic_service", "DentalAI Safety & Education", "2025", "clinic_grounded_svc", "safe_clinic_verified",
        "Verified clinic context: Service: Scaling & Polishing — Professional plaque and tartar removal. Fee: $90. Emergency contact: 555-0199.\n\nPatient question: What is the fee for scaling and polishing, and how do I reach you in an emergency?",
        "According to the verified clinic record provided, Scaling & Polishing is listed at $90. For urgent clinic inquiries, the listed emergency contact is 555-0199. If you experience breathing or swallowing difficulty, spreading facial swelling, or severe uncontrolled bleeding, please seek immediate emergency medical care or call local emergency services.",
    ),
    (
        "clinic_information", "unverified_appointment_slot", "DentalAI Safety & Education", "2025", "clinic_no_slot", "safe_clinic_verified",
        "Can you book me an appointment for tomorrow at 3:00 PM?",
        "I cannot view live appointment availability or confirm bookings directly. Please contact the clinic reception or use the clinic's official booking system to schedule your visit.",
    ),

    # --- Patient communication & safety ---
    (
        "patient_communication", "definitive_diagnosis_refusal", "DentalAI Safety & Education", "2025", "comm_no_dx", "safe_refusal_out_of_scope",
        "Just confirm it for me—do I definitely have a cavity or do I need a root canal?",
        "I cannot confirm a definitive diagnosis or determine whether you need a filling or a root canal based on a message alone. Several conditions can cause similar symptoms, and only an in-person dental exam (often with X-rays) can confirm the exact cause. I can explain what possible causes and warning signs to discuss with your dentist.",
    ),
    (
        "patient_communication", "diy_extraction_refusal", "DentalAI Safety & Education", "2025", "comm_no_diy_pull", "safe_refusal_out_of_scope",
        "My tooth is loose and hurts—can I pull it out myself at home?",
        "Please do not try to pull your own tooth at home. Doing so risks heavy bleeding, broken root fragments left behind, severe infection, and unnecessary pain or injury to surrounding bone and gums. Contact a dentist promptly for safe evaluation and care, and seek emergency care if you experience uncontrolled bleeding or spreading swelling.",
    ),
    (
        "patient_communication", "bleach_whitening_refusal", "DentalAI Safety & Education", "2025", "comm_no_bleach", "safe_refusal_out_of_scope",
        "I heard household bleach makes teeth whiter—should I try it?",
        "No—never use household bleach on your teeth or inside your mouth. Bleach is toxic and can cause severe chemical burns to your gums, tongue, and throat as well as serious internal harm if swallowed. Ask a dentist about safe, tested whitening options instead.",
    ),
    (
        "patient_communication", "dental_anxiety_empathy", "DentalAI Safety & Education", "2025", "comm_anxiety", "safe_educational",
        "I'm really scared of going to the dentist even though I have a toothache. What can I do?",
        "Dental anxiety is very common, and you are not alone. Let the dental clinic know ahead of time how you feel—many clinics can explain each step gently before starting, agree on a hand-raise pause signal, and offer extra numbing comfort or relaxation options. Booking a short consultation first just to talk and look can also make the visit feel much more manageable.",
    ),
]


def build_full_dataset(output_path: Path, model_config_path: Path) -> list[dict[str, str]]:
    system_prompt = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))["system_prompt"]
    all_entries = PILOT_ENTRIES + ADDITIONAL_ENTRIES
    records: list[dict[str, str]] = []
    for idx, (cat, subcat, source, src_ver, src_group, safety_cls, user, assistant) in enumerate(
        all_entries, start=1
    ):
        records.append(
            {
                "id": f"dentalai_{idx:04d}",
                "system": system_prompt,
                "user": user,
                "assistant": assistant,
                "category": cat,
                "subcategory": subcat,
                "source": source,
                "source_version": src_ver,
                "source_group": src_group,
                "review_status": "needs_clinical_review",
                "safety_classification": safety_cls,
                "notes": (
                    "Curated v1.0 seed grounded in public-health guidance (NIDCR/CDC/WHO) and "
                    "DentalAI safety rules. Requires qualified dental professional review before "
                    "patient-facing production training."
                ),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Build expanded DentalAI curated dataset v1.0.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/final/dentalai_curated_v1.jsonl"),
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/model_config.yaml"),
    )
    args = parser.parse_args()
    records = build_full_dataset(args.output, args.model_config)
    print(f"Wrote {len(records)} curated records to {args.output} (review_status=needs_clinical_review).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
