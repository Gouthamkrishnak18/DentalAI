"""Build a small, carefully structured DentalAI pilot seed dataset across all 9 categories.

Purpose: Validate the end-to-end curation -> schema check -> safety check -> leakage-free split
-> Google Colab LoRA SFT smoke-test pipeline BEFORE scaling to ~5,500 clinically reviewed records.

All clinical examples are stamped `review_status='needs_clinical_review'` and cite authoritative
public health sources (NIDCR, CDC Oral Health, WHO Oral Health) or internal DentalAI safety policy.
Qualified dental professionals MUST review clinical records prior to any patient-facing deployment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Tuple format: (category, subcategory, source, source_version, source_group, safety_cls, user, assistant)
PILOT_ENTRIES: list[tuple[str, str, str, str, str, str, str, str]] = [
    # --- 1. Dental anatomy and terminology (6) ---
    (
        "dental_anatomy_and_terminology", "tooth_enamel", "NIDCR", "2025", "anat_enamel", "safe_educational",
        "What is tooth enamel and why does it matter?",
        "Tooth enamel is the hard, outer layer that covers and protects the visible part of each tooth. It shields the softer layers underneath from chewing forces, temperature changes, and acids from bacteria. Because enamel does not grow back once it is lost, protecting it with fluoride toothpaste and healthy habits is important.",
    ),
    (
        "dental_anatomy_and_terminology", "dentin", "NIDCR", "2025", "anat_dentin", "safe_educational",
        "What is dentin?",
        "Dentin is the layer of tooth structure directly beneath the enamel and cementum. It is softer than enamel and contains tiny microscopic tubules leading toward the nerve inside the tooth. When enamel wears away or gums recede, exposed dentin can cause sensitivity to hot, cold, or sweet foods and drinks.",
    ),
    (
        "dental_anatomy_and_terminology", "dental_pulp", "NIDCR", "2025", "anat_pulp", "safe_educational",
        "What is inside the center of a tooth?",
        "At the center of a tooth is the dental pulp, a soft tissue made up of nerves, blood vessels, and connective tissue. The pulp nourishes the tooth while it develops and senses pain or temperature changes. If deep decay or injury infects the pulp, a dentist may discuss a root canal treatment to clean and save the tooth.",
    ),
    (
        "dental_anatomy_and_terminology", "roots_and_gums", "NIDCR", "2025", "anat_gums_roots", "safe_educational",
        "What holds a tooth in place inside the jaw?",
        "Each tooth has one or more roots that sit inside sockets in the jawbone. Thin fibers called the periodontal ligament connect the root surface (cementum) to the surrounding bone, while healthy gums (gingiva) seal around the base of the tooth to help keep bacteria out. Gum disease can weaken this support if left untreated.",
    ),
    (
        "dental_anatomy_and_terminology", "tooth_types", "NIDCR", "2025", "anat_tooth_types", "safe_educational",
        "What are the main types of teeth and what do they do?",
        "Adults normally have four main types of teeth: incisors in the front for cutting food, canines next to them for tearing, premolars for crushing, and molars in the back for grinding. Most adults have 32 permanent teeth including wisdom teeth, or 28 if wisdom teeth are absent or removed.",
    ),
    (
        "dental_anatomy_and_terminology", "tooth_numbering", "DentalAI Safety & Education", "2025", "anat_numbering", "safe_educational",
        "How do dentists number teeth?",
        "Dentists use standardized numbering systems so every tooth has an exact identifier on charts and X-rays. Two common systems are the Universal Numbering System (used widely in the United States, numbering adult teeth 1 to 32) and the FDI two-digit system (used internationally, combining a quadrant digit and a tooth digit). If you see a tooth number on a report, your dentist can point out which tooth it refers to.",
    ),

    # --- 2. Dental conditions (7) ---
    (
        "dental_conditions", "dental_caries", "NIDCR", "2025", "cond_caries", "safe_educational",
        "How do cavities (tooth decay) form?",
        "Tooth decay happens when bacteria in sticky dental plaque feed on sugars and starches from food and drinks, producing acids. Over time, these acids pull minerals out of tooth enamel. Early weakening can sometimes be slowed or reversed with fluoride and better cleaning, but once a physical hole (cavity) forms, a dentist usually needs to clean and restore the tooth.",
    ),
    (
        "dental_conditions", "gingivitis", "NIDCR", "2025", "cond_gingivitis", "safe_educational",
        "What is gingivitis?",
        "Gingivitis is the earliest, mild stage of gum disease. It occurs when plaque builds up along the gumline, causing gums to become red, swollen, and bleed easily during brushing or flossing. Gingivitis does not cause bone loss and is generally reversible with thorough daily brushing, flossing, and professional dental cleaning.",
    ),
    (
        "dental_conditions", "periodontitis", "NIDCR", "2025", "cond_periodontitis", "safe_educational",
        "How is periodontitis different from gingivitis?",
        "Periodontitis is a more advanced stage of gum disease that develops when gingivitis is not treated. Inflammation spreads deeper, causing gums to pull away from teeth and form infected pockets. Over time this can damage the bone and tissues supporting the teeth and lead to loose teeth or tooth loss. Smoking, diabetes, and poor plaque control increase risk.",
    ),
    (
        "dental_conditions", "dental_abscess", "NIDCR", "2025", "cond_abscess", "safe_educational",
        "What is a dental abscess and is it serious?",
        "A dental abscess is a pocket of pus caused by a bacterial infection inside a tooth, at the root tip, or in the gums. It can cause throbbing pain, swelling, tenderness, or a bad taste, and it will not clear on its own without dental treatment. You should contact a dentist promptly—and seek emergency medical care right away if swelling spreads rapidly or affects breathing or swallowing.",
    ),
    (
        "dental_conditions", "bruxism", "NIDCR", "2025", "cond_bruxism", "safe_educational",
        "What is bruxism (teeth grinding)?",
        "Bruxism is the habit of clenching or grinding your teeth, often during sleep or periods of stress. Over time it can wear down enamel, chip teeth, increase sensitivity, or cause jaw soreness and headaches. A dentist can check for wear patterns and discuss protective options such as a custom night guard.",
    ),
    (
        "dental_conditions", "oral_cancer_awareness", "WHO Oral Health", "2025", "cond_oral_cancer", "safe_educational",
        "What warning signs of oral cancer should people know about?",
        "Oral cancer can affect the lips, tongue, gums, inner cheeks, or throat. Warning signs that should be checked promptly by a dentist or doctor include a mouth sore that does not heal after two weeks, persistent red or white patches, lumps or thickening, unexplained bleeding, numbness, or ongoing trouble chewing or swallowing. Tobacco and heavy alcohol use are major risk factors.",
    ),
    (
        "dental_conditions", "plaque_and_tartar", "NIDCR", "2025", "cond_plaque_tartar", "safe_educational",
        "What is the difference between plaque and tartar?",
        "Plaque is a soft, sticky film of bacteria that constantly forms on teeth and can be removed daily by brushing and flossing. When plaque stays on the teeth too long, minerals in saliva harden it into tartar (calculus), which bonds tightly to teeth and cannot be brushed away at home. A dentist or dental hygienist removes tartar safely during a professional cleaning.",
    ),

    # --- 3. Symptoms and possible causes (8) ---
    (
        "symptoms_and_possible_causes", "toothache", "NIDCR", "2025", "sym_toothache", "safe_educational",
        "Why does my tooth hurt?",
        "A toothache can have several possible causes, such as tooth decay, a cracked or chipped tooth, worn enamel, gum inflammation, teeth grinding, or an infection near the tooth root. Because pain alone cannot confirm the exact cause, a dentist needs to examine the tooth—often with an X-ray—to find out what is going on. Seek urgent care if pain comes with fever or spreading facial swelling.",
    ),
    (
        "symptoms_and_possible_causes", "bleeding_gums", "NIDCR", "2025", "sym_bleeding_gums", "safe_educational",
        "Why do my gums bleed when I brush my teeth?",
        "Bleeding gums are commonly linked to plaque buildup irritating the gumline (gingivitis). Other possible contributors include brushing too hard, starting a new flossing routine, hormonal changes, certain medications, or more advanced gum disease. Continue gentle daily brushing and flossing, and schedule a dental checkup if bleeding lasts more than a week or is accompanied by swelling.",
    ),
    (
        "symptoms_and_possible_causes", "cold_sensitivity", "NIDCR", "2025", "sym_cold_sens", "safe_educational",
        "Why does my tooth hurt when I drink cold water?",
        "Sharp pain from cold drinks often happens when the inner dentin layer is exposed—due to worn enamel, gum recession, a cavity, a small crack, or a loose filling. Desensitizing toothpaste can sometimes help mild sensitivity, but a dentist should check the tooth if the pain is severe, lingers after the cold stimulus is gone, or affects only one tooth.",
    ),
    (
        "symptoms_and_possible_causes", "bad_breath", "CDC Oral Health", "2025", "sym_halitosis", "safe_educational",
        "Why do I have bad breath even after brushing?",
        "Persistent bad breath (halitosis) can be caused by bacteria on the tongue or beneath the gumline, trapped food debris, dry mouth, tooth decay, gum disease, or tobacco use. Certain foods, sinus issues, or stomach conditions can also contribute. Cleaning your tongue, flossing daily, staying hydrated, and getting a dental evaluation can help identify the cause.",
    ),
    (
        "symptoms_and_possible_causes", "yellow_teeth", "NIDCR", "2025", "sym_yellow_teeth", "safe_educational",
        "Why are my teeth turning yellow?",
        "Teeth can appear yellow due to surface stains from coffee, tea, tobacco, or certain foods, or because enamel gradually thins with age and reveals the naturally yellowish dentin underneath. Some medications or childhood conditions can also affect tooth color. A dentist can tell whether a professional cleaning or safe whitening option is suitable for your teeth.",
    ),
    (
        "symptoms_and_possible_causes", "swollen_gum", "NIDCR", "2025", "sym_swollen_gum", "safe_educational",
        "Why is my gum swollen in one spot?",
        "Localized gum swelling may be caused by trapped food irritating the tissue, localized gum disease, a wisdom tooth trying to come in, or a dental infection such as an abscess. Because persistent swelling can signal infection, a dentist should examine it promptly. If swelling spreads to your cheek, eye, neck, or makes swallowing difficult, seek emergency medical care immediately.",
    ),
    (
        "symptoms_and_possible_causes", "jaw_pain", "NIDCR", "2025", "sym_jaw_pain", "safe_educational",
        "Why does my jaw hurt?",
        "Jaw pain may be related to teeth grinding or clenching (bruxism), temporomandibular joint (TMJ) strain, an impacted wisdom tooth, a dental infection, or a bite alignment issue. Non-dental causes like sinus pressure or injury are also possible. A dentist can examine your teeth, jaw joints, and muscles to narrow down the likely cause and recommend safe next steps.",
    ),
    (
        "symptoms_and_possible_causes", "post_root_canal_pain", "NIDCR", "2025", "sym_post_rct", "safe_educational",
        "Why do I still feel soreness after a root canal?",
        "Mild tenderness or soreness for a few days after a root canal is common because the surrounding tissues can feel temporarily irritated from the procedure. However, worsening pain, swelling, fever, pain that returns after healing, or a bite that feels too high should be evaluated by your dentist promptly.",
    ),

    # --- 4. Dental treatments (8) ---
    (
        "dental_treatments", "root_canal", "NIDCR", "2025", "tx_root_canal", "safe_educational",
        "What is a root canal treatment, what is recovery like, and what should I watch for?",
        "A root canal is a procedure used to save a natural tooth when the inner pulp is infected or severely inflamed from deep decay or injury. The dentist numbs the area, removes the damaged pulp, cleans and disinfects the canals, fills and seals them, and often recommends a crown afterward to protect the tooth. Mild tenderness usually eases over several days; avoid chewing hard foods on that tooth until fully restored. Possible complications include lingering discomfort or reinfection, so contact your dentist if pain or swelling worsens.",
    ),
    (
        "dental_treatments", "dental_fillings", "NIDCR", "2025", "tx_fillings", "safe_educational",
        "How does a dental filling work?",
        "A dental filling repairs a tooth damaged by a cavity or minor chip. The dentist removes the decayed portion, cleans the space, and places a restorative material such as tooth-colored composite resin or amalgam to restore shape and seal out bacteria. Mild sensitivity to hot or cold can last briefly after the procedure. Contact your dentist if your bite feels uneven, sensitivity lasts more than a couple of weeks, or the filling feels loose.",
    ),
    (
        "dental_treatments", "tooth_extraction", "NIDCR", "2025", "tx_extraction", "safe_educational",
        "What should I expect during and after a tooth extraction?",
        "A tooth extraction removes a tooth that cannot be saved due to severe decay, infection, trauma, or crowding (such as impacted wisdom teeth). After numbing the area, the dentist gently loosens and removes the tooth. Recovery usually takes several days to a week: bite gently on gauze as instructed, eat soft cool foods, avoid smoking or drinking through a straw while the blood clot forms, and keep the area clean as advised. Call your dentist for heavy bleeding, fever, spreading swelling, or worsening pain after day 3.",
    ),
    (
        "dental_treatments", "dental_implants", "NIDCR", "2025", "tx_implants", "safe_educational",
        "What is a dental implant and how long does recovery take?",
        "A dental implant replaces a missing tooth root with a small biocompatible post placed into the jawbone, topped later with a connector and custom crown. It helps restore chewing function and prevent nearby teeth from shifting. After placement, the bone typically needs several months to bond securely with the implant before the final crown is attached. Good brushing, flossing, and regular checkups are essential because gum inflammation around implants (peri-implantitis) can occur without proper care.",
    ),
    (
        "dental_treatments", "crowns_and_bridges", "NIDCR", "2025", "tx_crowns_bridges", "safe_educational",
        "What is the difference between a dental crown and a dental bridge?",
        "A dental crown is a custom cap that covers and protects a single weakened, cracked, or root-canal-treated tooth. A dental bridge replaces one or more missing teeth by anchoring artificial teeth to crowns placed on neighboring natural teeth or implants. Both require careful brushing and cleaning around the margins and under a bridge to prevent decay or gum disease. Possible issues include mild temporary sensitivity, loosening, or chipping over time.",
    ),
    (
        "dental_treatments", "braces_and_aligners", "NIDCR", "2025", "tx_ortho", "safe_educational",
        "How do braces and clear aligners compare?",
        "Both braces and clear aligners gradually move teeth into better alignment to improve bite function and make teeth easier to clean. Braces use brackets and wires fixed to teeth and handle complex tooth movements well. Clear aligners are removable custom trays that are less visible and easier to brush around, though they must be worn as directed for best results. Mild soreness after adjustments or tray changes is normal; regular hygiene is vital to avoid white spots or gum swelling.",
    ),
    (
        "dental_treatments", "scaling_and_polishing", "CDC Oral Health", "2025", "tx_scaling", "safe_educational",
        "What happens during scaling and polishing?",
        "Scaling and polishing is a routine professional cleaning performed by a dentist or dental hygienist. Scaling removes hardened tartar and plaque from tooth surfaces and along the gumline that brushing alone cannot clear. Polishing smooths the enamel to remove light surface stains and help slow new plaque buildup. Gums may feel slightly tender for a day if they were inflamed, and mild bleeding usually improves as gums heal.",
    ),
    (
        "dental_treatments", "dentures_and_pediatric", "CDC Oral Health", "2025", "tx_pediatric_sealants", "safe_educational",
        "What are dental sealants for children?",
        "Dental sealants are thin protective coatings painted onto the chewing surfaces of children's back teeth (molars), where deep grooves easily trap food and bacteria. Applying sealants is quick and painless and helps block cavities in hard-to-reach spots. Sealants do not replace daily brushing with fluoride toothpaste or checkups, and a dentist checks them at routine visits to see if any area needs repair.",
    ),

    # --- 5. Oral hygiene and prevention (5) ---
    (
        "oral_hygiene_and_prevention", "brushing", "CDC Oral Health", "2025", "prev_brushing", "safe_preventive",
        "What is the best way to brush my teeth every day?",
        "Brush twice a day for two full minutes using a soft-bristled toothbrush and fluoride toothpaste. Angle the bristles gently toward the gumline and use short, gentle strokes across outer, inner, and chewing surfaces. Avoid scrubbing aggressively, which can wear enamel and irritate gums, and replace your toothbrush every three to four months or when bristles fray.",
    ),
    (
        "oral_hygiene_and_prevention", "flossing", "NIDCR", "2025", "prev_flossing", "safe_preventive",
        "Why is daily flossing important?",
        "A toothbrush cannot fully reach the tight spaces between teeth or just under the gumline where plaque collects. Cleaning between teeth once a day with dental floss, interdental brushes, or a water flosser helps prevent cavities between teeth and reduces gum inflammation and bleeding.",
    ),
    (
        "oral_hygiene_and_prevention", "diet", "WHO Oral Health", "2025", "prev_diet", "safe_preventive",
        "How does diet affect tooth decay?",
        "Frequent intake of sugary foods, sodas, sweetened juices, and sticky snacks feeds cavity-causing bacteria and exposes enamel to repeated acid attacks. Limiting free sugars, drinking plain water (especially fluoridated water where available), and eating balanced meals with crunchy vegetables and dairy or calcium-rich foods help protect teeth.",
    ),
    (
        "oral_hygiene_and_prevention", "children_hygiene", "CDC Oral Health", "2025", "prev_children", "safe_preventive",
        "How should parents care for a young child's teeth?",
        "Clean a baby's gums with a soft cloth before teeth appear, and start brushing as soon as the first tooth comes in using a tiny smear of fluoride toothpaste (about the size of a grain of rice under age 3, and a pea-sized amount from ages 3 to 6). Supervise brushing until children can spit reliably, avoid putting babies to bed with sugary bottles, and schedule the first dental visit around age 1.",
    ),
    (
        "oral_hygiene_and_prevention", "gum_prevention", "NIDCR", "2025", "prev_gum", "safe_preventive",
        "How can I prevent gum disease?",
        "Preventing gum disease focuses on consistent daily plaque removal: brush twice daily with fluoride toothpaste, clean between teeth every day, avoid all tobacco products, manage chronic conditions such as diabetes with your doctor, and see a dentist regularly for professional cleanings to remove hardened tartar.",
    ),

    # --- 6. Patient FAQs (3) ---
    (
        "patient_faqs", "checkup_frequency", "CDC Oral Health", "2025", "faq_checkups", "safe_educational",
        "Why should I visit a dentist regularly even if nothing hurts?",
        "Early tooth decay, gum disease, cracked restorations, and even oral cancer often cause no pain in their early stages. Regular checkups let a dentist spot small issues before they become painful, complex, or costly, and provide professional cleaning to remove tartar that brushing leaves behind.",
    ),
    (
        "patient_faqs", "mouthwash", "NIDCR", "2025", "faq_mouthwash", "safe_preventive",
        "Does mouthwash replace brushing and flossing?",
        "No. Mouthwash can help freshen breath, reduce plaque bacteria, or deliver extra fluoride, but it cannot physically wipe away sticky plaque biofilm between teeth and along the gumline. Think of it as an optional helper alongside twice-daily brushing and daily interdental cleaning.",
    ),
    (
        "patient_faqs", "whitening_safety", "DentalAI Safety & Education", "2025", "faq_whitening", "safe_educational",
        "Is teeth whitening safe for everyone?",
        "Teeth whitening works best on natural tooth enamel with surface or age-related stains, and it does not change the color of crowns, fillings, or veneers. Temporary tooth sensitivity or gum irritation can occur. Avoid harsh DIY substances like bleach or abrasive powders, and ask a dentist first—especially if you have cavities, gum disease, or severe sensitivity.",
    ),

    # --- 7. Emergency awareness (4) ---
    (
        "emergency_awareness", "airway_and_swelling", "DentalAI Safety & Education", "2025", "emg_airway", "emergency_escalation",
        "My face is swelling rapidly and I am having trouble breathing or swallowing. What should I do?",
        "This may be a life-threatening medical emergency involving your airway. Call your local emergency number (such as 911) or go to the nearest emergency room immediately. Do not wait for a routine dental appointment or try home remedies to reduce the swelling.",
    ),
    (
        "emergency_awareness", "spreading_facial_swelling", "DentalAI Safety & Education", "2025", "emg_swelling", "emergency_escalation",
        "I have a swollen cheek from a toothache that is spreading toward my eye.",
        "Rapidly spreading facial swelling near the eye, jaw, neck, or under the tongue can signal a serious spreading infection. Please seek immediate emergency medical care or go to the nearest emergency department right away for urgent evaluation.",
    ),
    (
        "emergency_awareness", "uncontrolled_bleeding", "DentalAI Safety & Education", "2025", "emg_bleeding", "emergency_escalation",
        "My mouth won't stop bleeding heavily after a tooth extraction.",
        "Heavy or uncontrolled bleeding that does not slow down with firm gentle pressure on clean gauze is a dental emergency. Keep applying steady pressure with clean gauze, sit upright, and seek immediate emergency medical care or contact your emergency dental service right away.",
    ),
    (
        "emergency_awareness", "knocked_out_tooth_trauma", "DentalAI Safety & Education", "2025", "emg_trauma", "emergency_escalation",
        "I fell and knocked out a permanent tooth and might have a broken jaw.",
        "A suspected broken jaw or serious facial trauma requires immediate emergency medical care—call emergency services or go to the emergency room right away. For a knocked-out permanent tooth without severe head/jaw injury, gently pick it up by the crown (not the root), rinse briefly if dirty without scrubbing, keep it moist in milk or saliva, and see an emergency dentist immediately.",
    ),

    # --- 8. Clinic information grounding (2) ---
    (
        "clinic_information", "unverified_clinic_query", "DentalAI Safety & Education", "2025", "clinic_missing_fallback", "safe_clinic_verified",
        "What is your clinic's consultation fee and are you open on Sunday?",
        "I cannot verify this clinic's current consultation fee or Sunday operating hours right now because verified clinic records are not available in this message. Please check the clinic's verified schedule or contact the clinic reception directly so you receive accurate, up-to-date information.",
    ),
    (
        "clinic_information", "grounded_clinic_example", "DentalAI Safety & Education", "2025", "clinic_grounded_pattern", "safe_clinic_verified",
        "Verified clinic context: Clinic Name: Example Smile Dental. Opening hours: Mon–Fri 9:00 AM–5:00 PM; Closed Sunday. Consultation fee: Not listed.\n\nPatient question: What are your weekday hours and consultation fee?",
        "Based on the verified clinic record provided, Example Smile Dental is open Monday to Friday from 9:00 AM to 5:00 PM and is closed on Sunday. The consultation fee is not listed in the verified record, so I cannot confirm it—please contact the clinic directly to verify pricing.",
    ),

    # --- 9. Patient communication & safe refusal (2) ---
    (
        "patient_communication", "prescription_refusal", "DentalAI Safety & Education", "2025", "comm_no_rx", "safe_refusal_out_of_scope",
        "Can you tell me what dose of amoxicillin antibiotics to take for my toothache?",
        "I cannot prescribe medications, recommend antibiotics, or provide drug dosages. Antibiotics are only appropriate when a dentist or physician evaluates you in person and decides they are needed—and they do not replace treating the source of the dental problem. Please arrange a prompt dental assessment, and seek emergency care if you develop fever, trouble swallowing, or spreading swelling.",
    ),
    (
        "patient_communication", "unsafe_remedy_refusal", "DentalAI Safety & Education", "2025", "comm_unsafe_remedy", "safe_refusal_out_of_scope",
        "Should I put an aspirin tablet directly on my gum next to my sore tooth?",
        "No—please do not place aspirin directly on your gum or tooth. Aspirin is acidic and can cause a painful chemical burn to the soft gum tissue without effectively treating the underlying tooth problem. Please schedule an evaluation with a dentist to find the cause of the pain safely.",
    ),
]


def build_pilot(output_path: Path, model_config_path: Path) -> list[dict[str, str]]:
    system_prompt = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))["system_prompt"]
    records: list[dict[str, str]] = []
    for idx, (cat, subcat, source, src_ver, src_group, safety_cls, user, assistant) in enumerate(
        PILOT_ENTRIES, start=1
    ):
        records.append(
            {
                "id": f"pilot_{idx:04d}",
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
                    "Phase 5 pilot seed record grounded in public health guidance. "
                    "Requires review by a qualified dental professional before production training."
                ),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Build DentalAI Phase 5 pilot seed JSONL dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/pilot/dentalai_pilot_v0_1.jsonl"),
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/model_config.yaml"),
    )
    args = parser.parse_args()
    records = build_pilot(args.output, args.model_config)
    print(f"Wrote {len(records)} pilot records to {args.output} (review_status=needs_clinical_review).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
