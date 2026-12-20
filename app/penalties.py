"""Reviewer-facing Uttar Pradesh statutory penalty references.

These are references for human review, not a fine calculation or challan.
"""

from __future__ import annotations


UP_TRAFFIC_DIRECTORATE = (
    "https://www.uppolice.gov.in/article/en/about-us-traffic-directorate"
)
INDIA_CODE_MOTOR_VEHICLES_ACT = (
    "https://www.indiacode.nic.in/bitstream/123456789/1798/1/eng.pdf"
)


def penalty_reference(event: dict) -> dict:
    rule = event.get("rule", "")
    if rule == "helmet":
        return {
            "jurisdiction": "Uttar Pradesh, India",
            "amount_text": "₹1,000",
            "section": "Motor Vehicles Act, 1988, section 194D with section 129",
            "source": UP_TRAFFIC_DIRECTORATE,
            "note": "Possible reference for a confirmed helmet offence; verify exemptions and current enforcement schedule.",
        }
    if rule == "seatbelt":
        return {
            "jurisdiction": "Uttar Pradesh, India",
            "amount_text": "₹1,000",
            "section": "Motor Vehicles Act, 1988, section 194B(1)",
            "source": UP_TRAFFIC_DIRECTORATE,
            "note": "Possible reference for a confirmed seat-belt offence.",
        }
    if rule == "motorcycle_passengers":
        return {
            "jurisdiction": "Uttar Pradesh, India",
            "amount_text": "₹1,000",
            "section": "Motor Vehicles Act, 1988, section 194C",
            "source": UP_TRAFFIC_DIRECTORATE,
            "note": "Applies to a confirmed motorcycle passenger-limit offence; verify the circumstances.",
        }
    if rule == "handheld_device":
        return {
            "jurisdiction": "Uttar Pradesh, India",
            "amount_text": "₹1,000 first offence; ₹10,000 subsequent offence",
            "section": "Motor Vehicles Act, 1988, section 184(c) and Central Motor Vehicles Rules, rule 21",
            "source": UP_TRAFFIC_DIRECTORATE,
            "note": "The app cannot determine whether the driver has a prior offence.",
        }
    if rule == "speeding":
        return {
            "jurisdiction": "Uttar Pradesh, India",
            "amount_text": "₹1,000–₹2,000 for a light motor vehicle; ₹2,000–₹4,000 for a medium/heavy passenger or goods vehicle",
            "section": "Motor Vehicles Act, 1988, section 183(1)",
            "source": INDIA_CODE_MOTOR_VEHICLES_ACT,
            "up_schedule": UP_TRAFFIC_DIRECTORATE,
            "note": "Confirm legal vehicle class and current UP schedule. The Act also provides for licence impounding on subsequent offences. Speed must be established with approved evidence; this prototype's estimate is not enforcement evidence.",
        }
    if rule == "wrong_way_travel":
        return {
            "jurisdiction": "Uttar Pradesh, India",
            "amount_text": "Potential section 184 penalty: ₹1,000–₹5,000 first offence; ₹10,000 for a subsequent offence within three years",
            "section": "Motor Vehicles Act, 1988, section 184 and explanation (e)",
            "source": INDIA_CODE_MOTOR_VEHICLES_ACT,
            "note": "Section 184 also provides possible imprisonment. Only an authority/court can determine whether the movement legally amounts to dangerous driving and which penalty applies.",
        }
    return {
        "jurisdiction": "Uttar Pradesh, India",
        "amount_text": "No amount mapped; legal review required",
        "section": None,
        "source": UP_TRAFFIC_DIRECTORATE,
        "note": f"No penalty reference is configured for rule '{rule or 'unknown'}'.",
    }


def evidence_penalty_label(event: dict) -> str:
    rule = event.get("rule", "")
    labels = {
        "helmet": "Helmet: INR 1,000",
        "seatbelt": "Seat belt: INR 1,000",
        "motorcycle_passengers": "Motorcycle passengers: INR 1,000",
        "handheld_device": "Phone: INR 1,000 first / INR 10,000 repeat",
        "speeding": "Speeding: INR 1,000-2,000 LMV / INR 2,000-4,000 heavy",
        "wrong_way_travel": "Wrong way: sec184 INR 1,000-5,000 first / INR 10,000 repeat",
    }
    return labels.get(rule, "Possible violation: legal review required") + " (review)"
