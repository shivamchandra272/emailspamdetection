"""
Curated, balanced Email Spam vs Ham dataset for training and evaluating
the scikit-learn TF-IDF + Ensemble classifier.

Includes:
- Classic spam (lottery/prize scams, crypto giveaways, get-rich-quick)
- Phishing / credential harvesting (fake bank alerts, suspended accounts)
- Hard positives (subtle promotional/scam emails)
- Legitimate Ham (work/engineering emails, order receipts, calendar invites)
- Hard negatives (legitimate emails containing words like 'account', 'urgent',
  'invoice', 'verify' in normal, non-malicious contexts to prevent false positives)
"""

SPAM_SAMPLES = [
    # Prize / Lottery / Giveaway Scams
    "URGENT: Congratulations! You have been selected to win a prize worth $5,000 cash bonus! Click here to claim now before your reward expires.",
    "You are our lucky winner! Claim your 100% free iPhone 17 today. Limited time offer, act now at http://claim-prize-now.xyz",
    "CONGRATULATIONS! Your email won $2,500,000 in the International Online Lottery. Reply with your bank details and full name to claim.",
    "Win a brand new MacBook Pro! You have 1 unclaimed reward waiting. Click here immediately: http://bit.ly/free-mac-claim",
    "Exclusive VIP Cash Bonus! Deposit $50 and get $5,000 guaranteed return within 24 hours. Risk free crypto investment!",
    "HURRY! Only 2 hours left to claim your $1,000 gift card. Click here to verify your shipping address now.",
    "You've been randomly selected for a $500 Amazon Gift Card! Complete this 30-second survey and claim now.",
    "FREE MONEY ALERT: Government grant of $12,000 approved in your name. Wire transfer processing fee required today.",
    "Jackpot Winner Notification: Your ticket matched 6 numbers! Contact our claims agent immediately to receive your prize.",
    "Congratulations! Your phone number won a luxury vacation package. Act now, limited time availability!",

    # Phishing / Account Suspension / Credential Harvesting
    "URGENT NOTICE: Your online banking password expired and your account suspended due to unusual activity. Click here to confirm your bank details.",
    "Security Alert: Your PayPal account has been locked! Verify your account within 24 hours or face permanent suspension: http://paypa1-verify.ru",
    "Action Required: Unusual sign-in attempt detected. Confirm your SSN and credit card PIN immediately to restore access.",
    "Your Netflix subscription payment failed. Update your billing card details now via this link to avoid account termination.",
    "IT Helpdesk Urgent: Your corporate email mailbox is 99% full and will be deactivated today. Click here to re-validate your password.",
    "Apple ID Locked: Someone tried to access your iCloud from an unrecognized device. Verify your identity now at http://apple-support-login.top",
    "IRS Tax Refund Pending: You are eligible for a $1,840 tax refund. Submit your bank routing number here to receive direct deposit.",
    "Final Warning: Your domain registration expires in 2 hours. Wire transfer $299 immediately to keep your website online.",
    "Microsoft Account Alert: Password expired! Click here to keep your current password and avoid losing all your files.",
    "DHL Express: Your package cannot be delivered due to unpaid customs fee of $2.99. Enter your credit card details here.",

    # Crypto / Financial / Loan Scams
    "URGENT: Elon Musk Crypto Giveaway! Send 0.1 BTC and receive 2.0 BTC back instantly. Limited time event!",
    "Pre-approved personal loan up to $50,000! No credit check, bad credit OK, instant cash in your bank account today.",
    "Make $3,500 per week working from home! Guaranteed income, no experience needed. Sign up risk free right now!",
    "Hot penny stock alert! This AI stock is set to explode 1000% tomorrow. Buy now before Wall Street catches on!",
    "Recover your lost crypto funds! Our blockchain recovery specialists guarantee 100% recovery. Contact us on Telegram now.",
    "Double your Ethereum in 48 hours with our automated AI trading bot! 99% win rate guaranteed.",
    "Unclaimed inheritance of $4.2 Million from a distant relative. Reply confidentially with your passport and bank account.",
    "Zero-interest credit card approved! Click here to activate your $15,000 credit limit before midnight.",

    # Promotional / Pharmaceutical / SEO / Shady Marketing Spam
    "Buy cheap prescription meds online without a prescription! Up to 80% discount, discreet worldwide shipping.",
    "Lose 25 lbs in 14 days with this miracle keto pill! Doctors hate this one weird trick. Order your free trial today!",
    "Rank #1 on Google overnight! Guaranteed 10,000 backlinks for only $49. Reply now to boost your website traffic.",
    "Meet hot singles in your area tonight! Free registration for the next 10 minutes. Click here to chat now.",
    "Wholesale luxury watches 90% off retail price! Authentic replicas, limited stock, act now!",
    "Your computer is infected with 5 critical viruses! Download our PC cleaner immediately to protect your data.",
    "URGENT BUSINESS PROPOSAL: Seeking a trustworthy partner to transfer $18,500,000 USD. You will receive 30% commission.",
    "Free casino spins! Claim your 500 free spins and $1,000 welcome bonus today. No deposit required!",
    "Attention: Your car warranty is about to expire! Call this toll-free number immediately to lock in your coverage.",
    "Earn passive income while you sleep! Join our exclusive affiliate program for $99 and make $10,000/month.",
    "Click here to unsubscribe or claim your special 95% discount voucher before it expires tonight!",
    "C1ick h3re to w1n a fr3e pr1ze! Limited t1me 0ffer, act n0w!",
    "FINAL NOTICE: Your account has been flagged for suspicious login. Click here to verify your password and billing info immediately.",
    "Congratulations! You have been chosen to receive a $1,000 Walmart gift card. Claim your reward now before midnight!",
    "Urgent Wire Transfer Needed: Please process $4,500 to our new overseas vendor account immediately. Keep this confidential.",
    "Earn $500 a day from your phone! No skills required, 100% free registration. Click here to start making cash today!",
    "Your package is held at customs! Pay $1.99 shipping fee at http://dhl-track-fee.xyz to release your parcel now.",
    "Exclusive Crypto Presale! Buy now for 500x guaranteed gains. Send ETH to our wallet address before the timer hits zero!",
    "WARNING: Your antivirus license expired! Your PC is exposed to hackers. Click here to renew with 85% discount now!",
    "You won $750,000 in the Mega Millions Sweepstakes! Reply with your phone number and bank details to claim your prize.",
    "Hot investment opportunity: Guaranteed 30% monthly return on gold and forex trading. Limited spots available, act now!",
    "Your bank account will be permanently closed in 12 hours unless you click here and confirm your PIN and card number.",
    "FREE Bitcoin Giveaway! Verify your wallet address now to receive 0.5 BTC instantly. Limited time only!",
    "Lose weight fast without diet or exercise! Order our miracle supplement risk free with 90% off today!",
    "Dear Beneficiary, we are holding $3.8 Million USD in your name. Send your ID and wire transfer fee to release funds.",
    "Congratulations! You qualified for debt forgiveness up to $40,000! Click here to claim your government relief check now.",
    "URGENT: Someone changed your banking password. Click http://secure-login-check.top immediately to cancel this request.",
    "Claim your free luxury cruise for two! Just pay a small processing fee today. Act now, offer expires in 1 hour!",
    "Work from home stuffing envelopes or reviewing products for $250/hour! Guaranteed weekly payout, sign up free!",
    "Your PayPal balance of $890 is on hold. Log in via this link and enter your credit card CVV to unlock your funds.",
]

HAM_SAMPLES = [
    # Work / Engineering / Team Collaboration
    "Hi team, attached please find the meeting agenda for tomorrow morning's team standup. We will cover the pull request review schedule and upcoming deployment milestones. Best regards, Alex.",
    "Your pull request #312 for documentation updates has been merged into main. Thanks for the review and clean unit tests!",
    "Hey Sarah, can we move our 2 PM product sync to 3:30 PM today? I have a conflict with the client onboarding call.",
    "Please find attached the Q4 quarterly budget spreadsheet and project timeline notes. Let me know if you have any feedback before Friday.",
    "Reminder: Production database maintenance is scheduled for Sunday 02:00 UTC. Expected downtime is 15 minutes. No action required from your team.",
    "Hi all, I've pushed the bug fix for the authentication timeout issue to the staging branch. Could someone review the diff?",
    "Welcome to the engineering team! Your onboarding checklist and laptop setup guide are available in Notion.",
    "Thanks for sending over the architecture diagram. The caching layer looks solid; let's discuss latency targets in tomorrow's standup.",
    "Meeting notes from today's design review: we agreed to use PostgreSQL for the analytics service and keep Redis for session state.",
    "Hi David, could you share the slides from yesterday's presentation? I'd like to reference the Q3 metrics in my report.",

    # Real Order Receipts / Shipping / Subscriptions (Legitimate)
    "Thanks for your purchase! Your order #48291 is confirmed and has shipped via standard delivery. Your invoice and tracking details are attached for your records.",
    "Your monthly cloud hosting invoice for November is ready. Total amount: $24.00. No action is needed as autopay is enabled.",
    "Order Confirmed: Thank you for shopping with BookStore. Estimated delivery date is Thursday, December 18.",
    "Your flight reservation to Chicago (Confirmation #KL9281) is confirmed. Check-in opens 24 hours before departure.",
    "Thank you for renewing your annual software license. Your receipt is attached below for expense reimbursement.",
    "Your grocery delivery has arrived and was left at your front door. Rate your delivery experience in the app.",

    # Hard Negatives (Legitimate emails containing words like 'urgent', 'account', 'verify', 'invoice', 'click')
    "Hi, I need an urgent review on the Q3 financial invoice before the 5 PM board meeting. Please check tab 2 of the attached spreadsheet.",
    "Welcome to Acme Dev! Please verify your email address to finish setting up your developer account, or ignore this email if you didn't sign up.",
    "Your two-factor authentication code is 482910. This code expires in 10 minutes. If you did not request this, please change your password in settings.",
    "Hi Mark, our vendor sent an updated invoice for the server hardware. Can you approve it in the procurement portal when you have a moment?",
    "Reminder: Your library book 'Designing Data-Intensive Applications' is due back in 3 days. You can renew it from your library account page.",
    "Thanks for contacting customer support! Ticket #90412 has been assigned to a specialist and we will follow up within one business day.",
    "Hey! Are we still on for coffee tomorrow at 10 AM? Let me know if the downtown cafe works for you.",
    "Mom: Don't forget we're having family dinner at 6:30 PM this Sunday. Bring your favorite dessert if you have time!",
    "Hi Professor, I have attached my final research paper PDF and Python notebook for CS-401. Please let me know if you received it.",
    "Weekly Digest: 3 new articles on machine learning interpretability, Scikit-Learn 1.6 release notes, and Python typing tips.",
    "Your dentist appointment is confirmed for Tuesday at 11:00 AM. Reply YES to confirm or call our office to reschedule.",
    "Hi team, just a heads-up that the office Wi-Fi password will be rotated next Monday morning. Check the internal wiki for the new credentials.",
    "Thanks for applying to the Data Scientist role! Our recruiting team is reviewing your resume and will reach out next week.",
    "Hey, I shared the Google Doc with the project roadmap. Click the document title in your Drive to leave comments.",
    "Notice: Your annual health benefits enrollment window closes on Friday at 5:00 PM. Log in to the HR portal to review your selections.",
    "Hi Lisa, great catching up at the conference! Here is the link to the open-source dataset we talked about.",
    "Your GitHub security alert: A dependency in your repository has a minor patch available. Review the Dependabot PR when convenient.",
    "Hi, could you please send me the updated contract PDF so our legal team can countersign it today?",
    "Reminder: Submit your timesheet for the current pay period before Friday noon.",
    "Happy birthday! Wishing you a fantastic year ahead—hope we can celebrate this weekend!",
    "The package you ordered from HardwareSupply has been delivered to your mailroom. Pickup code: 7741.",
    "Hi everyone, the recorded video from today's all-hands town hall is now uploaded to the company intranet.",
    "Thank you for your donation to the Local Food Bank. Your tax-deductible receipt is attached.",
    "Hey, I noticed a small typo in the README installation step. I'll open a quick pull request to fix it.",
    "Hi team, please review the updated API documentation before tomorrow's release freeze.",
    "Your monthly bank statement for November is now available in your online banking portal.",
    "Hi Priya, thanks for sending the signed NDA. I've countersigned and uploaded it to our shared folder.",
    "Reminder: Our weekly 1:1 meeting is scheduled for Thursday at 2:00 PM in Conference Room B.",
    "Your Amazon order of 'USB-C Hub' has been shipped and will arrive by Friday.",
    "Hi Alex, could you grant me read access to the analytics database for the Q4 dashboard?",
    "Thank you for attending today's webinar! Here is the slide deck and recording link we promised.",
    "Notice: Scheduled power maintenance in Building 2 this Saturday from 8 AM to 11 AM.",
    "Hi, I've attached the revised invoice #2048 with the corrected tax rate. Let me know if anything else is needed.",
    "Your password was successfully changed from your settings page. If this was you, no further action is needed.",
    "Hey everyone, we're ordering lunch for the sprint retrospective tomorrow—please add your order to the sheet.",
    "Welcome to Python Weekly! Here are this week's top tutorials on FastAPI, Pydantic, and scikit-learn.",
    "Hi Sam, the client approved the design mockups! Let's kick off frontend implementation on Monday.",
    "Your flight itinerary for Boston has been updated. View your boarding pass in the airline app.",
    "Just checking in on the bug ticket #1192—were you able to reproduce the issue on staging?",
    "Thanks for your feedback on the proposal. I've incorporated your edits into version 2.",
    "Reminder: Please complete your annual security awareness training on the internal portal by Friday.",
    "Hi Mom, I landed safely in Seattle and just got to the hotel. Will call you tonight!",
]


def get_dataset():
    """Return list of (text, label) tuples where label 1 = Spam, 0 = Ham."""
    rows = [(text, 1) for text in SPAM_SAMPLES] + [(text, 0) for text in HAM_SAMPLES]
    return rows
