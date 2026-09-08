"""Deterministic synthetic inbox generator.

The original email-research agent was trained on a public corporate email
corpus with synthetically generated question/answer pairs.  This module plays
the same role without shipping anyone's real mail: it generates a few hundred
plausible emails for one inbox owner from a cast of vendors, colleagues and
services, and -- crucially -- it knows which *facts* each email contains, so
``scenarios.py`` can turn them into questions with verifiable answers.

Design goals
------------
* **Deterministic.**  ``generate_inbox(seed)`` always yields the same inbox, so
  training, evaluation and tests agree on the data.
* **Search is necessary.**  Every fact-bearing sender sends several similar
  emails (monthly invoices, recurring syncs, multiple trips), so a question
  like "how much was the March invoice from Northwind Supplies?" has
  distractors that share most of their words with the target.  Answering blind
  is a guess; answering from the wrong email is wrong.
* **Noise.**  Digests, notifications and reminders carry no facts but do
  match generic keywords, which is what makes keyword choice matter.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Sequence, Tuple

OWNER_NAME = "Alex Rivera"
OWNER_EMAIL = "alex.rivera@example.com"
# The agent is told "today's date" so relative questions ("next", "last") are answerable.
TODAY = date(2024, 7, 1)

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


@dataclass
class Email:
    message_id: str
    date: date
    sender: str
    sender_name: str
    subject: str
    body: str
    to: str = OWNER_EMAIL

    def header(self) -> str:
        return f"From: {self.sender_name} <{self.sender}>\nDate: {self.date.isoformat()}\nSubject: {self.subject}"

    def as_text(self) -> str:
        return f"{self.header()}\n\n{self.body}"


@dataclass
class Fact:
    """One verifiable question about one email."""

    question: str
    answer: str
    source_message_id: str
    # Alternative spellings that should also count as correct.
    aliases: List[str] = field(default_factory=list)
    # Keywords a competent searcher would use; used ONLY by the offline mock
    # policy to emulate a skilled agent.  Never shown to a real model.
    hint_keywords: List[str] = field(default_factory=list)
    category: str = ""


def _fmt_date(d: date) -> str:
    return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"


def _money(rng: random.Random, lo: int, hi: int) -> str:
    return f"${rng.randint(lo, hi):,}.{rng.choice(['00', '50', '25', '75', '99'])}"


class _Ids:
    def __init__(self) -> None:
        self.n = 0

    def next(self) -> str:
        self.n += 1
        return f"m{self.n:04d}"


def generate_inbox(seed: int = 0, noise_emails: int = 140) -> Tuple[List[Email], List[Fact]]:
    """Return ``(emails, facts)`` for one deterministic synthetic inbox."""
    rng = random.Random(seed)
    ids = _Ids()
    emails: List[Email] = []
    facts: List[Fact] = []

    def add(email: Email, *new_facts: Fact) -> None:
        emails.append(email)
        facts.extend(new_facts)

    # ------------------------------------------------------------------
    # 1. Monthly invoices from several vendors (distractors: same vendor, other months)
    # ------------------------------------------------------------------
    vendors = [
        ("Northwind Supplies", "billing@northwind-supplies.example", "office supplies"),
        ("Contoso Cloud", "invoices@contoso-cloud.example", "cloud hosting"),
        ("Fabrikam Design", "accounts@fabrikam-design.example", "design retainer"),
        ("Tailspin Legal", "billing@tailspin-legal.example", "legal services"),
    ]
    used_invoice_numbers: set = set()
    for vendor_name, vendor_addr, service in vendors:
        for m in range(1, 7):
            d = date(2024, m, rng.randint(1, 6))
            inv_no = f"INV-2024-{m:02d}{rng.randint(10, 99)}"
            while inv_no in used_invoice_numbers:  # keep every invoice number unique
                inv_no = f"INV-2024-{m:02d}{rng.randint(10, 99)}"
            used_invoice_numbers.add(inv_no)
            amount = _money(rng, 300, 4800)
            due = d + timedelta(days=30)
            body = (
                f"Hello {OWNER_NAME},\n\n"
                f"Please find attached invoice {inv_no} for {service} rendered in {MONTHS[m - 1]} 2024.\n"
                f"Amount due: {amount}\nDue date: {_fmt_date(due)}\nPayment terms: Net 30\n\n"
                f"Thank you for your business,\n{vendor_name} Accounts Receivable"
            )
            e = Email(ids.next(), d, vendor_addr, f"{vendor_name} Billing",
                      f"Invoice {inv_no} - {MONTHS[m - 1]} {service}", body)
            month = MONTHS[m - 1]
            add(
                e,
                Fact(f"What is the invoice number on the {month} 2024 invoice from {vendor_name}?",
                     inv_no, e.message_id, hint_keywords=[vendor_name.split()[0], month, "invoice"],
                     category="invoice_number"),
                Fact(f"How much is the {month} 2024 invoice from {vendor_name}?",
                     amount, e.message_id, aliases=[amount.replace(",", "")],
                     hint_keywords=[vendor_name.split()[0], month, "invoice"], category="invoice_amount"),
                Fact(f"When is the {month} 2024 invoice from {vendor_name} due?",
                     _fmt_date(due), e.message_id, aliases=[due.isoformat()],
                     hint_keywords=[vendor_name.split()[0], month, "due"], category="invoice_due"),
            )

    # ------------------------------------------------------------------
    # 2. Recurring project syncs (distractors: same project, other dates)
    # ------------------------------------------------------------------
    projects = ["Atlas", "Borealis", "Kestrel"]
    colleagues = [
        ("Priya Natarajan", "priya.natarajan@example.com"),
        ("Tom Okafor", "tom.okafor@example.com"),
        ("Lena Fischer", "lena.fischer@example.com"),
    ]
    rooms = ["Room 4B", "the Aurora conference room", "Room 12", "the Harbor room", "Zoom (link in calendar)"]
    times = ["9:30 AM", "10:00 AM", "11:15 AM", "2:00 PM", "3:30 PM", "4:45 PM"]
    for project in projects:
        organiser = rng.choice(colleagues)
        for k in range(5):
            d = date(2024, 1 + k, rng.randint(8, 27))
            room, t = rng.choice(rooms), rng.choice(times)
            agenda = rng.choice(["roadmap review", "incident retro", "Q2 planning", "vendor demo", "launch checklist"])
            body = (
                f"Hi all,\n\nThe {project} sync is confirmed for {_fmt_date(d)} at {t} in {room}.\n"
                f"Agenda: {agenda}.\nPlease add any other topics to the shared doc before the meeting.\n\n"
                f"Thanks,\n{organiser[0]}"
            )
            e = Email(ids.next(), d - timedelta(days=rng.randint(1, 4)), organiser[1], organiser[0],
                      f"{project} sync - {_fmt_date(d)}", body)
            add(
                e,
                Fact(f"Where is the {project} sync on {_fmt_date(d)} being held?", room, e.message_id,
                     hint_keywords=[project, "sync", MONTHS[d.month - 1]], category="meeting_room"),
                Fact(f"What time does the {project} sync on {_fmt_date(d)} start?", t, e.message_id,
                     hint_keywords=[project, "sync", MONTHS[d.month - 1]], category="meeting_time"),
            )

    # ------------------------------------------------------------------
    # 3. Flights and hotels (distractors: several trips)
    # ------------------------------------------------------------------
    cities = ["Denver", "Austin", "Boston", "Seattle", "Chicago", "Lisbon"]
    for city in rng.sample(cities, 5):
        d = date(2024, rng.randint(1, 6), rng.randint(3, 26))
        code = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=6))
        flight = f"SK{rng.randint(100, 999)}"
        seat = f"{rng.randint(4, 32)}{rng.choice('ABCDEF')}"
        dep = rng.choice(["7:05 AM", "9:40 AM", "1:20 PM", "5:55 PM"])
        body = (
            f"Booking confirmed.\n\nConfirmation code: {code}\nFlight {flight} from Portland (PDX) to {city}\n"
            f"Departs {_fmt_date(d)} at {dep}\nSeat: {seat}\nFare class: Economy\n\n"
            f"Manage your booking online with your confirmation code.\nSkyline Air"
        )
        e = Email(ids.next(), d - timedelta(days=rng.randint(10, 30)), "reservations@skyline-air.example",
                  "Skyline Air", f"Your flight confirmation {code} - Portland to {city}", body)
        add(
            e,
            Fact(f"What is the confirmation code for the flight to {city}?", code, e.message_id,
                 hint_keywords=[city, "flight", "confirmation"], category="flight_code"),
            Fact(f"Which seat is booked on the flight to {city}?", seat, e.message_id,
                 hint_keywords=[city, "flight", "seat"], category="flight_seat"),
            Fact(f"What is the flight number for the trip to {city}?", flight, e.message_id,
                 hint_keywords=[city, "flight"], category="flight_number"),
        )
        hotel = rng.choice(["Harborview Inn", "The Meridian", "Grand Oak Hotel", "Lakeside Suites"])
        conf = f"H{rng.randint(100000, 999999)}"
        nights = rng.randint(1, 4)
        rate = _money(rng, 140, 320)
        hbody = (
            f"Your reservation at {hotel} {city} is confirmed.\n\nConfirmation number: {conf}\n"
            f"Check-in: {_fmt_date(d)}\nCheck-out: {_fmt_date(d + timedelta(days=nights))}\n"
            f"Nightly rate: {rate}\nCancellation: free until 48 hours before arrival.\n\nWe look forward to hosting you."
        )
        he = Email(ids.next(), d - timedelta(days=rng.randint(5, 20)), "stay@bookings.example", "StayEasy Bookings",
                   f"Reservation confirmed: {hotel} {city}", hbody)
        add(
            he,
            Fact(f"What is the hotel confirmation number for the stay in {city}?", conf, he.message_id,
                 hint_keywords=[city, "hotel", "confirmation"], category="hotel_conf"),
            Fact(f"What is the nightly rate for the hotel in {city}?", rate, he.message_id,
                 aliases=[rate.replace(",", "")], hint_keywords=[city, "hotel", "rate"], category="hotel_rate"),
        )

    # ------------------------------------------------------------------
    # 4. Shipped orders (distractors: several orders from the same shop)
    # ------------------------------------------------------------------
    items = ["standing desk mat", "USB-C dock", "noise-cancelling headphones", "mechanical keyboard",
             "monitor arm", "ergonomic chair", "webcam"]
    carriers = ["UPS", "FedEx", "USPS", "DHL"]
    for _ in range(6):
        d = date(2024, rng.randint(1, 6), rng.randint(1, 28))
        order = f"{rng.randint(100000, 999999)}"
        item = rng.choice(items)
        carrier = rng.choice(carriers)
        tracking = f"1Z{rng.randint(10**9, 10**10 - 1)}" if carrier == "UPS" else f"{rng.randint(10**11, 10**12 - 1)}"
        eta = d + timedelta(days=rng.randint(2, 7))
        body = (
            f"Good news - your order #{order} has shipped!\n\nItem: {item}\nCarrier: {carrier}\n"
            f"Tracking number: {tracking}\nEstimated delivery: {_fmt_date(eta)}\n\nThanks for shopping with Gearbox."
        )
        e = Email(ids.next(), d, "orders@gearbox-store.example", "Gearbox Store",
                  f"Your order #{order} has shipped", body)
        add(
            e,
            Fact(f"What is the tracking number for the {item} order?", tracking, e.message_id,
                 hint_keywords=[item.split()[-1], "tracking"], category="tracking"),
            Fact(f"Which carrier is delivering the {item}?", carrier, e.message_id,
                 hint_keywords=[item.split()[-1], "carrier"], category="carrier"),
        )

    # ------------------------------------------------------------------
    # 5. HR, subscriptions, deadlines, personal
    # ------------------------------------------------------------------
    for m in (2, 4, 6):
        start = date(2024, m, rng.randint(5, 20))
        days = rng.randint(2, 5)
        balance = rng.randint(6, 18)
        body = (
            f"Hi {OWNER_NAME.split()[0]},\n\nYour time-off request for {_fmt_date(start)} to "
            f"{_fmt_date(start + timedelta(days=days - 1))} ({days} days) has been approved.\n"
            f"Remaining PTO balance after this request: {balance} days.\n\nPeople Operations"
        )
        e = Email(ids.next(), start - timedelta(days=rng.randint(7, 21)), "people-ops@example.com",
                  "People Operations", f"PTO request approved - {MONTHS[m - 1]}", body)
        add(e, Fact(f"What was the remaining PTO balance after the {MONTHS[m - 1]} time-off request was approved?",
                    f"{balance} days", e.message_id, aliases=[str(balance)],
                    hint_keywords=["PTO", MONTHS[m - 1], "balance"], category="pto_balance"))

    services = [("Notely Pro", "notely"), ("CloudVault 2TB", "cloudvault"), ("Streamline Music", "streamline")]
    for name, slug in services:
        renew = date(2024, rng.randint(7, 12), rng.randint(1, 28))
        price = f"${rng.randint(4, 29)}.99"
        body = (
            f"Your {name} plan will renew automatically on {_fmt_date(renew)} for {price}/month.\n"
            f"No action is needed. Manage your plan at any time from your account settings.\n\n{name} Team"
        )
        e = Email(ids.next(), renew - timedelta(days=rng.randint(20, 40)), f"no-reply@{slug}.example", name,
                  f"Your {name} plan renews on {_fmt_date(renew)}", body)
        add(e, Fact(f"How much does the {name} plan cost per month?", price, e.message_id,
                    hint_keywords=[name.split()[0], "renew"], category="subscription_price"),
            Fact(f"On what date does the {name} plan renew?", _fmt_date(renew), e.message_id,
                 aliases=[renew.isoformat()], hint_keywords=[name.split()[0], "renew"], category="subscription_date"))

    for project in projects:
        owner = rng.choice(colleagues)
        deadline = date(2024, rng.randint(3, 8), rng.randint(1, 28))
        deliverable = rng.choice(["the security review", "the beta launch", "the data migration", "the pricing page"])
        body = (
            f"Team,\n\nAfter today's review the {project} milestone for {deliverable} is due on {_fmt_date(deadline)}.\n"
            f"{owner[0]} owns the deliverable; please route blockers through them.\n\nThanks"
        )
        e = Email(ids.next(), deadline - timedelta(days=rng.randint(15, 45)), "pmo@example.com", "PMO",
                  f"{project} milestone: {deliverable} deadline", body)
        add(e, Fact(f"When is the {project} milestone for {deliverable} due?", _fmt_date(deadline), e.message_id,
                    aliases=[deadline.isoformat()], hint_keywords=[project, "milestone", "due"], category="deadline"),
            Fact(f"Who owns the {project} deliverable for {deliverable}?", owner[0], e.message_id,
                 hint_keywords=[project, "milestone", "owns"], category="owner"))

    party = date(2024, 5, 18)
    body = (
        "Hey Alex!\n\nSam's surprise birthday party is on Saturday May 18 at 6:30 PM.\n"
        "Address: 418 Willow Lane, apartment 3C.\nPlease bring a dessert to share, and don't tell Sam!\n\nJordan"
    )
    e = Email(ids.next(), party - timedelta(days=9), "jordan.lee@example.com", "Jordan Lee",
              "Sam's surprise party - save the date", body)
    add(e, Fact("What is the address of Sam's surprise birthday party?", "418 Willow Lane, apartment 3C",
                e.message_id, aliases=["418 Willow Lane"], hint_keywords=["Sam", "party", "address"], category="address"),
        Fact("What should guests bring to Sam's birthday party?", "a dessert to share", e.message_id,
             aliases=["dessert"], hint_keywords=["Sam", "party", "bring"], category="party_item"))

    # ------------------------------------------------------------------
    # 6. Noise: digests, notifications, reminders (no facts)
    # ------------------------------------------------------------------
    noise_templates = [
        ("digest@techdigest.example", "Tech Digest", "This week in tech: {topic}",
         "Top stories this week cover {topic}. Read the full issue online.\n\nUnsubscribe at any time."),
        ("no-reply@calendar.example", "Calendar", "Reminder: {topic} tomorrow",
         "This is an automated reminder that {topic} is scheduled for tomorrow.\n"),
        ("security@example.com", "IT Security", "Action required: password rotation",
         "Your password expires in {n} days. Rotate it from the account portal. IT Security will never ask for your password by email."),
        ("no-reply@gearbox-store.example", "Gearbox Store", "Weekend deals on {topic}",
         "Save up to {n}% on {topic} this weekend only. Free shipping on orders over $50."),
        ("hr-news@example.com", "HR News", "Benefits enrollment update",
         "Open enrollment runs through the end of the month. Review your options in the benefits portal."),
        ("noreply@github.example", "Git Notifications", "[repo] PR #{n}: {topic}",
         "A pull request touching {topic} was opened and requests your review."),
    ]
    topics = ["monitor arms", "cloud hosting costs", "keyboards", "flight deals", "invoice automation",
              "the Atlas roadmap", "hotel loyalty programs", "design systems", "headphones", "the quarterly review"]
    for _ in range(noise_emails):
        sender, name, subj, body = rng.choice(noise_templates)
        topic, n = rng.choice(topics), rng.randint(3, 60)
        d = date(2024, rng.randint(1, 6), rng.randint(1, 28))
        emails.append(Email(ids.next(), d, sender, name, subj.format(topic=topic, n=n), body.format(topic=topic, n=n)))

    emails.sort(key=lambda e: (e.date, e.message_id))
    return emails, facts


def facts_by_category(facts: Sequence[Fact]) -> Dict[str, List[Fact]]:
    out: Dict[str, List[Fact]] = {}
    for f in facts:
        out.setdefault(f.category, []).append(f)
    return out


if __name__ == "__main__":
    emails, facts = generate_inbox()
    print(f"{len(emails)} emails, {len(facts)} facts")
    for e in emails[:3]:
        print("-" * 60)
        print(e.as_text())
