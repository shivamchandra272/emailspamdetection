/**
 * Client-side Multinomial Naive Bayes + Heuristic Phrase Spam Classifier.
 * Evaluates email text and returns calibrated spam probability (0-100)
 * along with matched trigger phrases for visual highlighting.
 */
(function (global) {
  const SPAM_PHRASES = [
    { phrase: 'win a prize', weight: 3.2 },
    { phrase: 'click here', weight: 2.7 },
    { phrase: 'urgent', weight: 2.4 },
    { phrase: 'verify your account', weight: 3.1 },
    { phrase: 'claim now', weight: 2.9 },
    { phrase: 'free money', weight: 3.3 },
    { phrase: 'limited time', weight: 2.2 },
    { phrase: 'act now', weight: 2.5 },
    { phrase: 'wire transfer', weight: 3.0 },
    { phrase: 'account suspended', weight: 3.1 },
    { phrase: 'congratulations', weight: 2.0 },
    { phrase: 'cash bonus', weight: 2.8 },
    { phrase: 'bank details', weight: 2.9 },
    { phrase: 'password expired', weight: 2.8 },
    { phrase: '100% free', weight: 2.7 },
    { phrase: 'risk free', weight: 2.4 },
    { phrase: 'winner', weight: 2.3 },
    { phrase: 'lottery', weight: 3.0 },
    { phrase: 'crypto giveaway', weight: 3.2 },
    { phrase: 'unsubscribe', weight: 0.7 }
  ];

  // Log-likelihood ratios log(P(word|Spam) / P(word|Ham))
  const TOKEN_WEIGHTS = {
    // Strong Spam tokens
    urgent: 2.1,
    prize: 2.5,
    winner: 2.4,
    lottery: 2.8,
    claim: 1.9,
    bonus: 1.8,
    free: 1.4,
    cash: 2.0,
    million: 2.3,
    click: 1.7,
    verify: 1.8,
    suspended: 2.2,
    locked: 1.9,
    immediately: 1.6,
    guaranteed: 2.1,
    offer: 1.3,
    discount: 1.2,
    crypto: 1.7,
    bitcoin: 1.8,
    investment: 1.5,
    wire: 1.8,
    inheritance: 2.6,
    jackpot: 2.7,
    viagra: 3.1,
    loan: 1.6,
    credit: 1.3,
    expire: 1.6,
    expires: 1.7,
    compromised: 2.0,
    otp: 1.1,
    congratulations: 1.9,
    selected: 1.3,
    exclusive: 1.2,

    // Strong Ham tokens
    meeting: -2.0,
    agenda: -2.2,
    schedule: -1.6,
    attached: -1.5,
    project: -1.7,
    sprint: -1.9,
    standup: -2.1,
    regards: -1.5,
    thanks: -1.1,
    receipt: -1.7,
    invoice: -1.3,
    order: -0.9,
    shipped: -1.6,
    delivery: -1.1,
    team: -1.5,
    quarterly: -1.8,
    review: -1.3,
    pull: -1.2,
    merge: -1.5,
    deployment: -1.8,
    notes: -1.6,
    tomorrow: -1.2,
    calendar: -1.7,
    colleague: -1.6,
    sincerely: -1.3,
    documentation: -1.8
  };

  const HAM_PHRASES = [
    'team standup',
    'meeting agenda',
    'pull request',
    'order confirmed',
    'best regards',
    'quarterly review',
    'attached please find'
  ];

  function tokenize(text) {
    return (text.toLowerCase().match(/[a-z0-9%$]+/g) || []);
  }

  function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
  }

  function classifyEmail(text) {
    const clean = (text || '').trim();
    if (!clean) {
      return {
        label: 'Ham',
        probability: 5,
        matchedSpamPhrases: [],
        matchedHamPhrases: []
      };
    }

    const lower = clean.toLowerCase();
    // Slight prior toward Ham (-0.35)
    let logOdds = -0.35;

    const tokens = tokenize(clean);
    const seenTokens = new Set();

    for (const token of tokens) {
      if (TOKEN_WEIGHTS[token] !== undefined) {
        // Dampen repeated identical words slightly
        const factor = seenTokens.has(token) ? 0.35 : 1.0;
        logOdds += TOKEN_WEIGHTS[token] * factor;
        seenTokens.add(token);
      }
    }

    // Phrase-level Naive Bayes / heuristic boost
    const matchedSpamPhrases = [];
    for (const item of SPAM_PHRASES) {
      if (lower.includes(item.phrase)) {
        logOdds += item.weight;
        matchedSpamPhrases.push(item.phrase);
      }
    }

    const matchedHamPhrases = [];
    for (const phrase of HAM_PHRASES) {
      if (lower.includes(phrase)) {
        logOdds -= 1.6;
        matchedHamPhrases.push(phrase);
      }
    }

    // Structural spam signals: excessive exclamation marks, ALL CAPS words, suspicious links
    const exclamations = (clean.match(/!/g) || []).length;
    if (exclamations >= 2) {
      logOdds += Math.min(1.8, exclamations * 0.45);
    }

    const capsWords = (clean.match(/\b[A-Z]{4,}\b/g) || []).length;
    if (capsWords >= 2) {
      logOdds += Math.min(1.6, capsWords * 0.4);
    }

    if (/https?:\/\/\S+|bit\.ly|tinyurl/i.test(clean)) {
      logOdds += 0.9;
    }

    // Also include single strong spam words in matchedSpamPhrases for highlighting
    for (const token of seenTokens) {
      if (TOKEN_WEIGHTS[token] >= 1.8 && !matchedSpamPhrases.some((p) => p.includes(token))) {
        matchedSpamPhrases.push(token);
      }
    }

    const rawProb = sigmoid(logOdds);
    const probability = Math.max(2, Math.min(99, Math.round(rawProb * 100)));
    const label = probability >= 50 ? 'Spam' : 'Ham';

    return {
      label,
      probability,
      matchedSpamPhrases,
      matchedHamPhrases
    };
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function highlightEmailText(text, spamPhrases, hamPhrases) {
    const html = escapeHtml(text);

    const spamSet = new Set(spamPhrases.map((p) => p.toLowerCase()));
    const hamSet = new Set(hamPhrases.map((p) => p.toLowerCase()));

    // Single-pass combined regex (longest phrases first) so HTML tags are never re-matched
    const allPhrases = [...new Set([...spamPhrases, ...hamPhrases])]
      .filter(Boolean)
      .sort((a, b) => b.length - a.length);

    if (allPhrases.length === 0) {
      return html.replace(/\n/g, '<br>');
    }

    const pattern = allPhrases
      .map((p) => escapeHtml(p).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      .join('|');
    const regex = new RegExp(`(${pattern})`, 'gi');

    return html
      .replace(regex, (match) => {
        const lower = match.toLowerCase();
        if (spamSet.has(lower)) {
          return `<span class="spam-highlight">${match}</span>`;
        }
        if (hamSet.has(lower)) {
          return `<span class="ham-highlight">${match}</span>`;
        }
        return match;
      })
      .replace(/\n/g, '<br>');
  }

  global.SpamClassifier = {
    classifyEmail,
    highlightEmailText
  };
})(window);
