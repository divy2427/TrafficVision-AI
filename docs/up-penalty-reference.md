# Uttar Pradesh penalty references

The app adds a `penalty_reference` object to every detected event and overlays a short version on the evidence frame. These are **possible legal references for a reviewer**, not a finding that an offence occurred and not an imposed fine. The app cannot issue a challan.

Amounts below are taken from the Uttar Pradesh Police Traffic Directorate's online compounding schedule and the Motor Vehicles Act text hosted by India Code. Confirm the current notification, jurisdiction, vehicle category, prior-offence status, and any exception before using a figure. A detector result alone is not sufficient evidence.

| Detector flag | Possible reference | Legal reference |
| --- | --- | --- |
| Missing helmet | ₹1,000 | MV Act §194D with §129; the Act also provides a three-month licence disqualification. Check statutory/state exceptions and whether the rider is actually in scope. |
| Missing seat belt | ₹1,000 | MV Act §194B(1) |
| Motorcycle passenger limit | ₹1,000 | MV Act §194C; confirm that more than one passenger in addition to the driver is actually carried. |
| Handheld device | ₹1,000 first offence; ₹10,000 subsequent offence | MV Act §184(c) and Central Motor Vehicles Rules rule 21; the app does not know prior offence history. |
| Speeding | MV Act range: ₹1,000–₹2,000 for a light motor vehicle, or ₹2,000–₹4,000 for a medium/heavy passenger or goods vehicle | MV Act §183(1). The UP schedule lists ₹2,000 and ₹4,000 respectively and marks the item not compoundable. The Act also provides for licence impounding on subsequent offences. Confirm class and enforcement route; this prototype's speed estimate is not approved enforcement evidence. |
| Wrong-way travel | If legally found to be dangerous driving under §184: ₹1,000–₹5,000 first offence; ₹10,000 subsequent offence within three years. Section 184 also provides possible imprisonment. | MV Act §184 and explanation (e). The model can misread lane direction; a human must establish the authorised flow and legal facts. |

Other detections receive “No amount mapped; legal review required” until a reliable, specific rule and current official amount are configured. Do not add up repeated frame detections as separate tickets: the same event can appear in multiple frames.

## Sources

- [Uttar Pradesh Police Traffic Directorate: compounding charges and traffic offence schedule](https://www.uppolice.gov.in/article/en/about-us-traffic-directorate) — helmet, seat belt, motorcycle passenger limit, phone-use, and UP speeding schedule entries.
- [India Code: Motor Vehicles Act, 1988](https://www.indiacode.nic.in/bitstream/123456789/1798/1/eng.pdf) — sections 183, 184, and 194B–194D.

The previously supplied July 2020 notification is not used as the current price list. Check the official Uttar Pradesh e-challan/traffic authority source for the applicable amount on the date and place of an actual case.
