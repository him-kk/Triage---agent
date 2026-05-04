"""
Corpus builder for support documentation.

Supports:
- Scraping support websites
- Loading local documents
- Chunking and indexing
- Corpus quality scoring
"""

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from .config_loader import get_config
from .retrieval import CorpusManager


class CorpusBuilder:
    """Build and manage support corpus."""
    
    # Sample support documentation for each company
    # In production, these would be scraped from live sites
    DEFAULT_CORPUS = {
        "HackerRank": {
            "getting_started.txt": """
Getting Started with HackerRank

Welcome to HackerRank! This guide will help you get started with our platform.

Creating an Account
To create a HackerRank account, visit hackerrank.com and click Sign Up. You can sign up using your email, Google, or GitHub account. After signing up, you'll receive a verification email. Click the link to verify your account.

Dashboard Overview
Your dashboard shows your progress, upcoming assessments, and recommended challenges. Use the navigation bar to access different sections: Practice, Compete, Jobs, and Leaderboard.

Taking Assessments
When invited to an assessment, you'll receive an email with a link. Click the link to start. Make sure you have a stable internet connection and a compatible browser (Chrome, Firefox, Safari, or Edge).

Supported Browsers
We recommend using the latest versions of Chrome, Firefox, Safari, or Microsoft Edge. Internet Explorer is not supported.
""",
            "assessments.txt": """
HackerRank Assessments Guide

About Assessments
HackerRank assessments are used by companies to evaluate technical skills. They may include coding challenges, multiple-choice questions, and project-based tasks.

Before the Assessment
- Test your setup using the compatibility check
- Ensure your camera and microphone work (if required)
- Find a quiet, well-lit location
- Have your ID ready for verification

During the Assessment
- Read all instructions carefully
- You can usually skip questions and return to them later
- Use the built-in code editor with syntax highlighting
- Run test cases before submitting
- Monitor the timer in the top-right corner

Proctoring and Plagiarism Detection
Some assessments use proctoring to ensure integrity. This may include webcam monitoring, screen recording, and plagiarism detection. Attempts to cheat will be flagged and reported to the hiring company.

Technical Issues During Assessment
If you experience technical issues during an assessment:
1. Refresh the page - your progress is usually saved
2. Try a different browser
3. Check your internet connection
4. Contact support with the assessment ID if problems persist

Assessment Results
Results are typically sent to the inviting company, not directly to candidates. Contact your recruiter for your results.
""",
            "interviews.txt": """
HackerRank Interview Products

CodePair
CodePair is our live interviewing platform. It allows interviewers and candidates to collaborate on code in real-time. Features include:
- Real-time collaborative code editor
- Video and audio communication
- Drawing mode for whiteboard-style questions
- Pre-loaded question library
- Candidate replay for review

Interview Preparation
To prepare for a HackerRank interview:
- Practice on our platform beforehand
- Test your camera, microphone, and internet
- Join the interview room a few minutes early
- Have a backup communication method ready

Interview Studio
Interview Studio allows companies to create structured interview experiences with custom questions, evaluation rubrics, and automated scheduling.

Recording and Privacy
Interview sessions may be recorded for review purposes. Candidates are notified before recording begins. Recordings are stored securely and access is limited to authorized hiring team members.
""",
            "billing.txt": """
HackerRank Billing and Subscriptions

Plans and Pricing
HackerRank offers several plans:
- Individual: Free access to practice challenges
- Interviewer: For small teams conducting interviews
- Team: For growing teams with collaboration features
- Enterprise: Full-featured plan with advanced analytics and support

Upgrading Your Plan
To upgrade, go to Settings > Billing and select your desired plan. You can pay monthly or annually (annual plans include a discount).

Payment Methods
We accept major credit cards (Visa, Mastercard, American Express) and PayPal. For Enterprise plans, we also support invoice-based payment.

Billing Cycle
Your billing cycle starts on the day you upgrade. You'll be charged automatically on the same day each month or year.

Invoices
Invoices are available in Settings > Billing > Invoices. You can download PDFs or export to CSV.

Canceling Your Subscription
To cancel, go to Settings > Billing and click Cancel Subscription. You'll continue to have access until the end of your billing period. No partial refunds are provided.

Refund Policy
Refunds are handled on a case-by-case basis. Contact billing@hackerrank.com with your account details and reason for the refund request.
""",
            "account_issues.txt": """
HackerRank Account Management

Resetting Your Password
If you forgot your password, click "Forgot Password" on the login page. Enter your email and we'll send a reset link. The link expires in 24 hours.

Account Locked
Your account may be locked after multiple failed login attempts. Wait 30 minutes and try again, or reset your password. If still locked, contact support.

Two-Factor Authentication
Enable 2FA in Settings > Security for added protection. We support authenticator apps and SMS. If you lose access to your 2FA method, contact support with proof of identity.

Deleting Your Account
To delete your account, go to Settings > Account > Delete Account. This action is irreversible and will remove all your data, including submissions and progress. Active subscriptions must be canceled first.

Profile Settings
Update your profile information in Settings > Profile. You can add your photo, bio, skills, and social links.

Account Security Tips
- Use a strong, unique password
- Enable two-factor authentication
- Don't share your login credentials
- Be cautious of phishing emails pretending to be from HackerRank
""",
            "api.txt": """
HackerRank API Documentation

Getting Started with the API
The HackerRank API allows you to integrate our platform with your systems. API access is available on Team and Enterprise plans.

Authentication
All API requests require an API key. Generate your key in Settings > API. Include the key in the Authorization header: Authorization: Bearer YOUR_API_KEY.

Rate Limits
Rate limits vary by plan:
- Interviewer: 100 requests/hour
- Team: 500 requests/hour
- Enterprise: 2000 requests/hour

If you exceed the rate limit, you'll receive a 429 Too Many Requests response.

Common Endpoints
- GET /v1/tests - List all assessments
- POST /v1/tests - Create a new assessment
- GET /v1/candidates - List candidates
- GET /v1/reports/:id - Get candidate report

Webhooks
Configure webhooks to receive real-time notifications about assessment events. Webhooks can be set up in Settings > Integrations > Webhooks.

Error Handling
The API returns standard HTTP status codes. 4xx errors indicate client issues, while 5xx errors indicate server problems. Retry requests with exponential backoff for 5xx errors.

SDKs and Libraries
Official SDKs are available for Python, JavaScript, and Java. Community-supported libraries exist for other languages.
""",
        },
        "Claude": {
            "getting_started.txt": """
Getting Started with Claude

What is Claude?
Claude is an AI assistant created by Anthropic. It can help with writing, analysis, coding, math, and many other tasks through natural conversation.

Accessing Claude
You can access Claude through:
- The web interface at claude.ai
- The Claude mobile app (iOS and Android)
- The Claude API for developers
- Slack integration (Claude for Work)

Creating an Account
Sign up at claude.ai with your email address. You'll need to verify your email before you can start using Claude. Some regions may have waitlists.

Starting a Conversation
Click "New Chat" to start a conversation. Type your question or task in the input box. Claude works best with clear, specific instructions.

Conversation Tips
- Be specific about what you want
- Provide context and examples
- Break complex tasks into smaller steps
- Use the upload button to share files (images, PDFs, text files)
""",
            "api.txt": """
Claude API Documentation

Overview
The Claude API allows developers to integrate Claude's capabilities into their applications. The API uses standard HTTP requests and returns JSON responses.

Getting API Access
1. Create an account at console.anthropic.com
2. Navigate to the API Keys section
3. Generate a new API key
4. Store your key securely - it won't be shown again

Authentication
Include your API key in the x-api-key header of every request.

API Models
Available models include:
- claude-3-opus: Most capable model for complex tasks
- claude-3-sonnet: Balanced performance and speed
- claude-3-haiku: Fastest model for simple tasks

Rate Limits
Rate limits depend on your plan:
- Free trial: Limited requests
- Build plan: 50 requests/minute
- Scale plan: Custom limits

If you exceed rate limits, you'll receive a 429 error. Contact support to increase your limits.

Usage and Pricing
API usage is billed based on input and output tokens. Pricing varies by model. Monitor your usage in the Console dashboard.

Prompt Engineering
For best results:
- Be clear and specific in your prompts
- Use XML tags to structure complex inputs
- Set max_tokens to control response length
- Use system prompts to set behavior
""",
            "billing.txt": """
Claude Billing and Plans

Available Plans
- Free: Limited access to Claude.ai with usage caps
- Pro: $20/month - Higher usage limits, priority access
- Team: $25/user/month - Team collaboration features
- Enterprise: Custom pricing - SSO, audit logs, dedicated support

API Pricing
API usage is pay-per-token:
- Input tokens: Text you send to Claude
- Output tokens: Text Claude generates
- Pricing varies by model capability

Monitoring Usage
Track your usage in the Console dashboard. Set up billing alerts to avoid unexpected charges.

Payment Methods
We accept major credit cards and ACH transfers for Enterprise accounts.

Invoices
Download invoices from the Console > Billing section. Invoices are generated monthly.

Upgrading or Downgrading
Change your plan in Account Settings. Changes take effect at the next billing cycle. Downgrading may reduce your usage limits.

Canceling
Cancel your subscription in Account Settings. You'll retain access until the end of your billing period. API keys remain active for free-tier limits.
""",
            "account.txt": """
Claude Account Management

Account Settings
Manage your account at claude.ai/settings. You can update your email, password, and profile information.

Forgot Password
Click "Forgot Password" on the login page. We'll send a reset link to your email. Links expire in 24 hours.

Two-Factor Authentication
Enable 2FA in Security Settings for added protection. We recommend using an authenticator app.

Account Security
- Never share your API keys
- Use environment variables for keys in code
- Rotate keys regularly
- Monitor for unusual usage patterns

Organization Management
Team and Enterprise admins can manage members, set usage limits, and configure security policies in the Admin Dashboard.

Data and Privacy
Your conversations are used to improve Claude's performance. You can delete conversation history in your account settings. For Enterprise accounts, data handling is governed by your agreement.

Deleting Your Account
To delete your account, go to Settings > Account > Delete. This will remove all your data and conversations. Active subscriptions must be canceled first.
""",
            "safety.txt": """
Claude Safety and Usage Policies

Content Policy
Claude will not generate:
- Hate speech or discriminatory content
- Instructions for violence or illegal activities
- Sexually explicit content involving minors
- Malware or exploits

Handling Refusals
If Claude declines a request, it's because the request violates our safety guidelines. Rephrasing the request won't change the outcome if the underlying intent remains problematic.

Reporting Issues
If you encounter harmful outputs or safety issues, report them through the feedback button in the interface or email safety@anthropic.com.

Privacy Practices
- Conversations may be reviewed for safety and quality
- We don't sell your personal data
- Enterprise conversations are handled per your agreement
- You can delete your conversation history

Responsible AI Use
When using Claude:
- Review outputs before using them in critical applications
- Don't rely on Claude for medical, legal, or financial advice without verification
- Be aware that Claude can make mistakes
- Attribute AI-generated content appropriately

Constitutional AI
Claude is trained using Constitutional AI, a method that aligns the model with human values through principle-based training rather than exhaustive rule lists.
""",
            "features.txt": """
Claude Features and Capabilities

Document Analysis
Upload PDFs, Word documents, images, and text files for Claude to analyze. Claude can summarize, extract information, answer questions about documents, and compare multiple files.

Code Assistance
Claude can help with:
- Writing and debugging code
- Explaining code functionality
- Translating between programming languages
- Generating test cases
- Code review and optimization

Creative Writing
Claude can assist with drafting emails, essays, stories, poems, and marketing copy. Provide style guidelines and examples for best results.

Data Analysis
Upload CSV or Excel files for analysis. Claude can calculate statistics, identify trends, create visualizations (through code), and generate insights.

Math and Reasoning
Claude handles mathematical problems, logical puzzles, and step-by-step reasoning. For complex math, ask Claude to show its work.

Multilingual Support
Claude understands and responds in many languages, including Spanish, French, German, Chinese, Japanese, and more. Quality may vary for less common languages.

Context Window
Claude can process up to 200K tokens (approximately 150,000 words) in a single conversation, allowing for analysis of long documents and extended discussions.

Artifacts
Claude can create and modify artifacts - self-contained content like code snippets, documents, and web pages that appear in a dedicated window alongside the chat.
""",
        },
        "Visa": {
            "payments.txt": """
Visa Payment Services

How Visa Payments Work
When you use your Visa card, the transaction flows through several steps: authorization, clearing, and settlement. Visa facilitates communication between your bank (issuer) and the merchant's bank (acquirer).

Card-Not-Present Transactions
For online and phone transactions, merchants use additional security measures:
- Address Verification Service (AVS)
- Card Verification Value (CVV2)
- 3D Secure authentication (Verified by Visa)

Contactless Payments
Tap your card or device on the reader for quick, secure transactions. Contactless payments use NFC technology and are protected by the same security as chip transactions.

Payment Security
Visa uses multiple layers of security:
- Tokenization replaces card numbers with unique tokens
- Encryption protects data in transit
- Fraud monitoring systems analyze transaction patterns
- Zero Liability policy protects against unauthorized charges

Cross-Border Payments
Visa enables payments in different currencies. Exchange rates are determined by your card issuer. Foreign transaction fees may apply depending on your card terms.

Dispute Resolution
If you have a dispute with a merchant:
1. First try to resolve directly with the merchant
2. If unresolved, contact your card issuer
3. The issuer may initiate a chargeback process
4. Provide documentation to support your claim
""",
            "security.txt": """
Visa Security Features

Chip Technology
Visa chip cards contain embedded microprocessors that generate unique transaction codes for each purchase, making counterfeiting extremely difficult.

Tokenization
Visa Token Service replaces sensitive card data with unique digital identifiers (tokens). Merchants store tokens instead of actual card numbers, reducing breach risk.

Biometric Authentication
Visa supports fingerprint, facial recognition, and other biometric methods for authentication, providing convenience without sacrificing security.

Real-Time Fraud Monitoring
Visa's advanced AI systems monitor transactions in real-time, looking for unusual patterns that may indicate fraud. Suspicious transactions may be blocked or flagged for verification.

3D Secure
Verified by Visa (3D Secure) adds an extra layer of security for online transactions. Cardholders verify their identity with a one-time password or biometric check.

Security Best Practices
- Never share your PIN or CVV
- Monitor your statements regularly
- Set up transaction alerts
- Report lost or stolen cards immediately
- Use strong, unique passwords for online banking
- Be cautious of phishing emails and calls
""",
            "fraud.txt": """
Visa Fraud Prevention and Reporting

Reporting Fraud
If you suspect fraud on your Visa card:
1. Contact your card issuer immediately (number on back of card)
2. Report to local law enforcement if identity theft is involved
3. File a report with relevant authorities
4. Monitor your credit reports

Types of Fraud
- Card-present fraud: Stolen or counterfeit cards used in person
- Card-not-present fraud: Unauthorized online or phone transactions
- Identity theft: Someone opens accounts using your information
- Account takeover: Fraudster gains access to your existing accounts
- Skimming: Devices steal card data at ATMs or terminals

Visa's Zero Liability Policy
Visa's Zero Liability policy means you won't be held responsible for unauthorized charges made with your card or account information. Report unauthorized charges promptly.

Fraud Prevention Tips
- Sign up for transaction alerts
- Review statements monthly
- Use secure networks for online transactions
- Don't save card details on unfamiliar websites
- Shred documents containing card information
- Use virtual card numbers for online shopping when available

After Fraud is Reported
Your issuer will investigate and may issue a provisional credit during the investigation. Keep all documentation related to the fraud. The investigation typically takes 5-10 business days.

EMV Chip Technology
Chip cards generate unique codes for each transaction, making copied data useless for future transactions. Always insert your chip rather than swiping when possible.
""",
            "cards.txt": """
Visa Card Products

Types of Visa Cards
- Visa Classic: Standard benefits for everyday purchases
- Visa Gold: Enhanced benefits and higher limits
- Visa Platinum: Premium benefits, travel insurance, concierge
- Visa Signature: Luxury benefits, travel perks, purchase protection
- Visa Infinite: Top-tier benefits, exclusive experiences, premium services

Debit vs Credit Cards
Visa Debit cards draw funds directly from your bank account. Visa Credit cards allow you to borrow up to a credit limit and pay later. Both offer Visa's security protections.

Prepaid Cards
Visa Prepaid cards are loaded with funds in advance. They're ideal for budgeting, travel, or gifting. They're not linked to a bank account or credit line.

Virtual Cards
Virtual cards generate temporary card numbers for online purchases. They protect your actual card number and can be set with spending limits and expiration dates.

Adding Cards to Digital Wallets
You can add your Visa card to Apple Pay, Google Pay, Samsung Pay, and other digital wallets. Look for the "Add to Wallet" option in your banking app or wallet app.

Card Benefits
Common Visa benefits include:
- Purchase protection
- Extended warranty
- Travel insurance
- Rental car coverage
- Roadside assistance
- Concierge services (premium cards)

Applying for a Visa Card
Contact a participating bank or financial institution to apply for a Visa card. Approval depends on your credit history and income.
""",
            "merchants.txt": """
Visa Merchant Services

Accepting Visa Payments
Merchants can accept Visa payments through:
- Point-of-sale (POS) terminals
- Online payment gateways
- Mobile payment solutions
- Contactless readers

Merchant Fees
Merchants pay interchange fees and assessment fees for each transaction. Fees vary based on:
- Card type (debit vs credit)
- Transaction type (in-person vs online)
- Merchant category
- Processing volume

Payment Gateway Integration
To accept Visa online, integrate a certified payment gateway. Major providers include Stripe, Square, Adyen, and PayPal. The gateway handles authorization and settlement.

PCI Compliance
Merchants handling card data must comply with PCI DSS (Payment Card Industry Data Security Standard). Requirements include:
- Secure network infrastructure
- Cardholder data protection
- Vulnerability management
- Access control measures
- Regular monitoring and testing

Chargebacks
A chargeback occurs when a cardholder disputes a transaction. The merchant may be required to provide evidence that the transaction was valid. Excessive chargebacks can result in penalties or loss of processing privileges.

Visa Direct
Visa Direct enables real-time push payments to cards. Use cases include:
- P2P transfers
- Gig economy payouts
- Insurance claims
- Refunds

Merchant Support
Visa provides dispute resolution tools, fraud management solutions, and analytics through the Visa Merchant Center.
""",
            "account.txt": """
Visa Account Services

Managing Your Visa Account
Access your account through your card issuer's website or app. Visa does not directly issue cards or maintain accounts - your bank does.

Online Account Access
Most issuers provide online banking where you can:
- View transactions and statements
- Make payments
- Set up alerts
- Dispute charges
- Update personal information
- Request credit limit changes

Lost or Stolen Cards
Report lost or stolen cards immediately to your issuer. Most issuers provide 24/7 hotlines. You won't be liable for unauthorized charges reported promptly under Visa's Zero Liability policy.

Changing Your PIN
Contact your issuer or visit an ATM to change your PIN. Some issuers allow PIN changes through their mobile app.

Statement and Billing
Statements are typically issued monthly. You can choose paper or electronic statements. Review all charges and report discrepancies promptly.

Setting Up Alerts
Configure transaction alerts through your issuer's app or website. Options include:
- All transactions
- Transactions above a threshold
- International transactions
- Online or contactless transactions

Updating Contact Information
Keep your contact information current with your issuer to receive fraud alerts and important notifications.
""",
        },
    }
    
    def __init__(self, output_dir: str = "./corpus"):
        self.output_dir = Path(output_dir)
        self.config = get_config()
    
    def build_default_corpus(self):
        """Build the default support corpus from embedded documentation."""
        console_import = __import__("rich.console", fromlist=["Console"])
        console = console_import.Console()
        
        console.print("[blue]Building default support corpus...[/blue]")
        
        for company, files in self.DEFAULT_CORPUS.items():
            company_dir = self.output_dir / company.lower()
            company_dir.mkdir(parents=True, exist_ok=True)
            
            for filename, content in files.items():
                filepath = company_dir / filename
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content.strip())
                
                console.print(f"  [green]Created {filepath}[/green]")
        
        console.print(f"[green]Default corpus built at {self.output_dir}[/green]")
    
    def load_corpus(self) -> CorpusManager:
        """Load corpus from the output directory."""
        from .retrieval import load_support_corpus
        return load_support_corpus(str(self.output_dir))
    
    def add_document(self, company: str, filename: str, content: str):
        """Add a custom document to the corpus.
        
        Args:
            company: Company name (HackerRank, Claude, Visa).
            filename: Document filename.
            content: Document content.
        """
        company_dir = self.output_dir / company.lower()
        company_dir.mkdir(parents=True, exist_ok=True)
        
        filepath = company_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        
        print(f"Added document: {filepath}")
    
    def get_corpus_stats(self) -> Dict:
        """Get statistics about the corpus."""
        stats = {
            "total_files": 0,
            "total_size_bytes": 0,
            "companies": {},
        }
        
        for company_dir in self.output_dir.iterdir():
            if company_dir.is_dir():
                company = company_dir.name
                files = list(company_dir.glob("*.txt"))
                company_stats = {
                    "files": len(files),
                    "total_size": sum(f.stat().st_size for f in files),
                }
                stats["companies"][company] = company_stats
                stats["total_files"] += company_stats["files"]
                stats["total_size_bytes"] += company_stats["total_size"]
        
        return stats
