(() => {
  "use strict";

  const PRESETS = {
    gacha_unlucky: {
      name: "手遊 SSR 抽卡",
      p: 1.5,
      n: 100,
      k: 0,
      nlp: "我玩手遊 SSR 機率 1.5%，連續抽了 100 抽居然 0 隻！",
    },
    blindbox: {
      name: "盲盒抽隱藏款",
      p: 1.39,
      n: 20,
      k: 1,
      nlp: "泡泡瑪特盲盒隱藏款機率 1/72，買了 20 盒中 1 個！",
    },
    concert: {
      name: "演唱會搶票／抽籤",
      p: 8.0,
      n: 15,
      k: 0,
      nlp: "演唱會實名制登記中籤率約 8%，我跟朋友共搶 15 次全槓龜",
    },
    receipt: {
      name: "統一發票對獎",
      p: 0.5,
      n: 200,
      k: 3,
      nlp: "統一發票中獎率約 0.5%，這期對了 200 張發票中 3 張",
    },
    gacha_lucky: {
      name: "傳說級雙黃蛋",
      p: 0.6,
      n: 10,
      k: 2,
      nlp: "手遊機率 0.6%，十連抽居然一次出 2 隻五星！",
    },
  };

  const state = {
    p: 1.5,
    n: 100,
    k: 0,
    contextLabel: "手遊 SSR 抽卡",
    persona: "roast",
    simCounts: [],
    bins: [],
    lastStats: null,
  };

  // DOM Elements
  const probInput = document.getElementById("probInput");
  const probSlider = document.getElementById("probSlider");
  const trialsInput = document.getElementById("trialsInput");
  const trialsSlider = document.getElementById("trialsSlider");
  const hitsInput = document.getElementById("hitsInput");
  const hitsSlider = document.getElementById("hitsSlider");
  const fractionHint = document.getElementById("fractionHint");
  const expectedMini = document.getElementById("expectedMini");
  const nlpInput = document.getElementById("nlpInput");
  const nlpParseBtn = document.getElementById("nlpParseBtn");
  const nlpFeedback = document.getElementById("nlpFeedback");
  const runBtn = document.getElementById("runBtn");
  const presetChips = document.getElementById("presetChips");
  const personaPills = document.getElementById("personaPills");
  const apiProvider = document.getElementById("apiProvider");
  const apiKeyInput = document.getElementById("apiKeyInput");

  const verdictCard = document.getElementById("verdictCard");
  const verdictEmoji = document.getElementById("verdictEmoji");
  const verdictTitle = document.getElementById("verdictTitle");
  const prValue = document.getElementById("prValue");
  const verdictOneLiner = document.getElementById("verdictOneLiner");

  const metricExpected = document.getElementById("metricExpected");
  const metricActualSub = document.getElementById("metricActualSub");
  const metricTailLabel = document.getElementById("metricTailLabel");
  const metricPValue = document.getElementById("metricPValue");
  const metricAnalogy = document.getElementById("metricAnalogy");
  const metricZScore = document.getElementById("metricZScore");
  const metricZSub = document.getElementById("metricZSub");
  const metricSuspicion = document.getElementById("metricSuspicion");
  const metricSuspicionSub = document.getElementById("metricSuspicionSub");

  const aiSpeech = document.getElementById("aiSpeech");
  const aiModeBadge = document.getElementById("aiModeBadge");
  const mythText = document.getElementById("mythText");
  const speakBtn = document.getElementById("speakBtn");
  const autoVoiceToggle = document.getElementById("autoVoiceToggle");

  const canvas = document.getElementById("simCanvas");
  const ctx = canvas.getContext("2d");
  const chartTooltip = document.getElementById("chartTooltip");
  const chartDesc = document.getElementById("chartDesc");

  // --- Exact Math Helpers (Log-Space Binomial + Bayesian Beta-Binomial) ---
  const logFactCache = [0];
  function logFactorial(n) {
    for (let i = logFactCache.length; i <= n; i++) {
      logFactCache[i] = logFactCache[i - 1] + Math.log(i);
    }
    return logFactCache[n];
  }

  function binomPMF(k, n, p) {
    if (k < 0 || k > n) return 0;
    if (p <= 0) return k === 0 ? 1 : 0;
    if (p >= 1) return k === n ? 1 : 0;
    const logC = logFactorial(n) - logFactorial(k) - logFactorial(n - k);
    return Math.exp(logC + k * Math.log(p) + (n - k) * Math.log(1 - p));
  }

  function computeExactStats(n, p, k) {
    const pmf = new Array(n + 1);
    let pLess = 0;
    let pExact = 0;
    let pGreater = 0;

    for (let i = 0; i <= n; i++) {
      const val = binomPMF(i, n, p);
      pmf[i] = val;
      if (i < k) pLess += val;
      else if (i === k) pExact = val;
      else pGreater += val;
    }

    const expected = n * p;
    const sd = Math.sqrt(Math.max(1e-12, n * p * (1 - p)));
    const zScore = (k - expected) / sd;
    const midPR = (pLess + 0.5 * pExact) * 100;

    // One-sided tail in the direction of the user's result
    const isBelowMean = k < expected;
    const tailProb = isBelowMean ? pLess + pExact : pGreater + pExact;

    // Bayesian Suspicion Index: H0: p = p0 vs H1: p ~ Uniform(0, p0)
    // Marginal likelihood L(H1) = P(Bin(n+1, p0) >= k+1) / (p0 * (n+1))
    let pBinN1GeK1 = 0;
    for (let i = k + 1; i <= n + 1; i++) {
      pBinN1GeK1 += binomPMF(i, n + 1, p);
    }
    const lH0 = Math.max(1e-300, pExact);
    const lH1 = p > 0 ? pBinN1GeK1 / (p * (n + 1)) : 0;
    const bf10 = lH1 / lH0;
    // Conservative prior P(H1) = 0.20 (assume honest unless data convinces us)
    const priorOdds = 0.2 / 0.8;
    const postOdds = priorOdds * bf10;
    const suspicionProb = (postOdds / (1 + postOdds)) * 100;

    return {
      pmf,
      expected,
      sd,
      zScore,
      midPR,
      pLess,
      pExact,
      pGreater,
      isBelowMean,
      tailProb,
      suspicionProb,
      bf10,
    };
  }

  // --- Monte Carlo 10,000 Players Simulation ---
  function runMonteCarlo(n, p, exactPMF, numPlayers = 10000) {
    const counts = new Int32Array(n + 1);
    if (n <= 120) {
      for (let player = 0; player < numPlayers; player++) {
        let hits = 0;
        for (let t = 0; t < n; t++) {
          if (Math.random() < p) hits++;
        }
        counts[hits]++;
      }
    } else {
      // Exact inverse-CDF sampling from exact Binomial PMF for instant speed
      const cdf = new Float64Array(n + 1);
      let acc = 0;
      for (let i = 0; i <= n; i++) {
        acc += exactPMF[i];
        cdf[i] = acc;
      }
      cdf[n] = 1;
      for (let player = 0; player < numPlayers; player++) {
        const u = Math.random();
        let lo = 0;
        let hi = n;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (cdf[mid] < u) lo = mid + 1;
          else hi = mid;
        }
        counts[lo]++;
      }
    }
    return counts;
  }

  // --- Natural Language Parser (AI 情境讀心) ---
  function parseChineseNumber(str) {
    const map = {
      零: 0, 一: 1, 二: 2, 兩: 2, 三: 3, 四: 4, 五: 5,
      六: 6, 七: 7, 八: 8, 九: 9, 十: 10, 百: 100,
    };
    if (/^\d+(\.\d+)?$/.test(str)) return parseFloat(str);
    if (str === "十") return 10;
    if (str.length === 2 && str[0] === "十" && map[str[1]] !== undefined) return 10 + map[str[1]];
    if (str.length === 2 && str[1] === "十" && map[str[0]] !== undefined) return map[str[0]] * 10;
    if (map[str] !== undefined) return map[str];
    return null;
  }

  function parseNaturalLanguage(raw) {
    const text = raw.trim();
    if (!text) return null;

    // 1. Detect context label
    let contextLabel = "日常抽獎／機率事件";
    if (/手遊|原神|星鐵|崩鐵|抽卡|SSR|UR|五星|保底|卡池|十連/.test(text)) {
      contextLabel = "手遊抽卡";
    } else if (/盲盒|泡泡瑪特|公仔|盒玩|隱藏款/.test(text)) {
      contextLabel = "盲盒抽隱藏款";
    } else if (/票|演唱會|抽籤|中籤|候補/.test(text)) {
      contextLabel = "搶票／抽籤";
    } else if (/發票|樂透|彩券|刮刮樂/.test(text)) {
      contextLabel = "發票／彩券";
    }

    // 2. Detect probability p (%)
    let p = null;
    const pctMatch = text.match(/(\d+(?:\.\d+)?)\s*[%％]/);
    const fracMatch = text.match(/(\d+(?:\.\d+)?)\s*\/\s*(\d+(?:\.\d+)?)/);
    const zhFracMatch = text.match(/(\d+)\s*分之\s*(\d+)/);
    const perThousand = text.match(/千分之\s*(\d+(?:\.\d+)?)/);
    const perHundred = text.match(/百分之\s*(\d+(?:\.\d+)?)/);

    if (pctMatch) {
      p = parseFloat(pctMatch[1]);
    } else if (fracMatch && parseFloat(fracMatch[2]) > 0) {
      p = (parseFloat(fracMatch[1]) / parseFloat(fracMatch[2])) * 100;
    } else if (zhFracMatch && parseFloat(zhFracMatch[1]) > 0) {
      p = (parseFloat(zhFracMatch[2]) / parseFloat(zhFracMatch[1])) * 100;
    } else if (perThousand) {
      p = parseFloat(perThousand[1]) / 10;
    } else if (perHundred) {
      p = parseFloat(perHundred[1]);
    }

    // 3. Detect hits k first (so we don't confuse hits with trials)
    let k = null;
    let textWithoutK = text;
    const zeroHitPattern = /(?:槓龜|沒中|都沒中|全滅|掛零|一無所有|(?:^|[^\d])0\s*[隻張個顆把])/;
    const kExplicitMatch = text.match(/(?:中了?|出了?|抽到|獲得|中到|只中|才中|拿到)\s*(\d+)\s*(?:隻|張|個|次|顆|支|把|SSR|五星)?/);

    if (kExplicitMatch) {
      k = parseInt(kExplicitMatch[1], 10);
      textWithoutK = text.replace(kExplicitMatch[0], " ");
    } else if (zeroHitPattern.test(text)) {
      k = 0;
    } else if (/雙黃蛋/.test(text)) {
      k = 2;
    } else {
      const zhK = text.match(/(?:中了?|出了?|抽到)\s*([一二兩三四五六七八九十])/);
      if (zhK) {
        k = parseChineseNumber(zhK[1]);
        textWithoutK = text.replace(zhK[0], " ");
      }
    }

    // 4. Detect trials n from remaining text
    let n = null;
    const nMatch = textWithoutK.match(/(?:共|連|買了?|對了?|搶了?|抽了?|試了?|總共)?\s*(\d+)\s*(?:抽|次|盒|張|包|回|輪)/);
    if (nMatch) {
      n = parseInt(nMatch[1], 10);
    } else if (/十連抽/.test(text)) {
      n = 10;
    } else {
      const zhN = textWithoutK.match(/([一二兩三四五六七八九十]+)\s*(?:抽|次|盒|張)/);
      if (zhN) n = parseChineseNumber(zhN[1]);
    }

    return { contextLabel, p, n, k };
  }

  // --- Tier & AI Diagnosis Engine ---
  function getTier(midPR) {
    if (midPR >= 95) {
      return {
        cls: "tier-emperor",
        emoji: "👑",
        title: "天選之人・宇宙級歐皇",
      };
    }
    if (midPR >= 70) {
      return {
        cls: "tier-lucky",
        emoji: "✨",
        title: "歐洲觀光客・手氣偏旺",
      };
    }
    if (midPR >= 30) {
      return {
        cls: "tier-normal",
        emoji: "⚖️",
        title: "標準平民・宇宙均值守護者",
      };
    }
    if (midPR >= 8) {
      return {
        cls: "tier-unlucky",
        emoji: "🌧️",
        title: "微非酋體質・有點小背",
      };
    }
    return {
      cls: "tier-cursed",
      emoji: "💀",
      title: "統計學奇蹟級非酋",
    };
  }

  function formatAnalogy(tailProb) {
    if (tailProb >= 0.45) return "幾乎每 2 個人就有 1 個跟你一樣";
    const oneIn = Math.max(2, Math.round(1 / Math.max(1e-6, tailProb)));
    if (oneIn <= 50) return `大約每 ${oneIn} 人就會出現 1 位`;
    if (oneIn <= 1000) return `相當於 ${oneIn} 人中才會出現的罕見體質`;
    const coins = Math.max(1, Math.round(-Math.log2(Math.max(1e-9, tailProb))));
    return `約等於連續丟出 ${coins} 次同面硬幣`;
  }

  function buildBuiltinAICommentary(n, pPct, k, stats, contextLabel, persona) {
    const exp = stats.expected.toFixed(2);
    const pr = stats.midPR.toFixed(1);
    const tailPct = (stats.tailProb * 100).toFixed(2);
    const susp = stats.suspicionProb.toFixed(0);
    const isLucky = k >= stats.expected;

    let p1 = "";
    let p2 = "";
    let myth = "";

    if (persona === "roast") {
      if (stats.midPR >= 95) {
        p1 = `各位觀眾！在「${contextLabel}」裡面，大家理論上平均只會中 ${exp} 次，結果你硬生生抱走 ${k} 次！你的運氣 PR 值高達 ${pr}，把 10,000 個平行宇宙的自己按在地上摩擦。`;
        p2 = `建議今天出門走路小心一點，因為你把這禮拜的幸運額度都先刷爆了，這種事發生的機率只有 ${tailPct}%，其他人只能吃檸檬！`;
      } else if (stats.midPR >= 65) {
        p1 = `老實說你今天算很順了！在 ${n} 次嘗試中期望值本來只有 ${exp} 次，你拿到 ${k} 次（PR ${pr}），已經跑贏超過六成的模擬玩家。`;
        p2 = `雖然還沒到傳說級歐皇，但絕對沒有資格喊非！暗改懷疑指數只有 ${susp}%，可以放心繼續玩（但記得設停損）。`;
      } else if (stats.midPR >= 25) {
        p1 = `先冷靜！別一臉悲憤好像被系統針對一樣——你這波運氣 PR 值是 ${pr}，在 10,000 個模擬玩家中完全落在「正常人區間」！`;
        p2 = `理論上平均會中 ${exp} 次，你中 ${k} 次，會出現這種結果（或更低）的機率高達 ${tailPct}%。你不是非酋，你只是體感記憶太會放大失望而已！`;
      } else if (stats.midPR >= 6) {
        p1 = `拍拍你的肩膀，這次確實有點背！理論平均該有 ${exp} 次，你只拿到 ${k} 次，運氣排在後段班（PR ${pr}）。`;
        p2 = `不過先別急著去客服拍桌子：這種衰度在統計上仍有 ${tailPct}% 的發生率（暗改懷疑指數 ${susp}%），大概就是 ${formatAnalogy(stats.tailProb)}，還算大自然的正常隨機波動。`;
      } else {
        p1 = `天啊……螢幕前的同學請起立致敬！理論期望值 ${exp} 次，你居然只中 ${k} 次，PR 值直接跌到 ${pr}，屬於 ${formatAnalogy(stats.tailProb)} 的奇蹟級非酋！`;
        p2 = stats.suspicionProb >= 70
          ? `而且貝氏統計給出的「暗改機率懷疑指數」已經飆到 ${susp}%！如果這家廠商沒有寫保底機制，真的建議截圖存證去檢查公告機率是不是寫錯了！`
          : `雖然體感超痛，但因為樣本數只有 ${n} 次，暗改懷疑指數為 ${susp}%，數學上還不能直接判廠商死刑——只能說你今天被機率之神選中當分母了。`;
      }
    } else if (persona === "tutor") {
      p1 = `在「${contextLabel}」的設定下（單次機率 ${pPct}%、嘗試 ${n} 次），二項分佈告訴我們期望值 E[X] = ${exp} 次，標準差約 ${stats.sd.toFixed(2)} 次。你實際中了 ${k} 次，換算成 Z 分數為 ${stats.zScore.toFixed(2)}，PR 值約 ${pr}。`;
      p2 = isLucky
        ? `你的表現高於理論平均，落在這側極端區間的機率只有 ${tailPct}%。這說明隨機分佈本來就會製造出少數特別幸運的樣本！`
        : `你目前落在平均值的左側，發生「這麼少或更少」的機率是 ${tailPct}%。根據貝氏推論，在樣本數為 ${n} 的情況下，機率被調低的懷疑指數為 ${susp}%（通常超過 75% 才算有較強統計證據）。`;
    } else {
      // detective
      p1 = `🔍 案件檔案：「${contextLabel}」｜公告機率 ${pPct}%｜觀測樣本 n=${n}｜實際命中 k=${k}。理論預期應出現 ${exp} 次，但現場只發現 ${k} 次（PR ${pr}）。`;
      p2 = stats.suspicionProb >= 75
        ? `🚨 警報亮起！貝氏懷疑指數高達 ${susp}%！單靠純隨機出現這種偏差的機率僅 ${tailPct}%。本偵探合理懷疑背後存在「未公開條件」或「實際機率低於公告」。`
        : `📁 暫列為「純屬巧合」。目前貝氏暗改懷疑指數只有 ${susp}%（發生機率 ${tailPct}%）。以現有 ${n} 筆證據還不足以起訴官方，通常是大腦的「倖存者偏差／體感放大」在作祟！`;
    }

    // Educational myth buster tailored to the situation
    if (k === 0 && n <= 30 && pPct <= 5) {
      myth = `很多人以為「機率 2% 抽 30 次應該至少中 1 次」，其實完全沒中（0.98³⁰）的機率高達 ${((1 - pPct / 100) ** n * 100).toFixed(1)}%！小樣本時槓龜才是常態，不是系統針對你。`;
    } else if (isLucky) {
      myth = `抽到好東西時很容易覺得「今天手氣特別玄學」或「這個時段出率比較高」，其實在一萬個玩家裡面，本來就註定會有前 ${Math.max(1, Math.round(100 - stats.midPR))}% 的人剛好站上浪頭！`;
    } else {
      myth = `小心「賭徒謬誤」：就算你前面已經連槓 ${n} 次，每一次獨立抽獎的機率依然是 ${pPct}%，不會因為前面很衰、下一抽就自動累積運氣（除非遊戲有明寫「保底機制」）。`;
    }

    return { p1, p2, myth };
  }

  async function maybeCallExternalLLM(n, pPct, k, stats, contextLabel, persona) {
    const provider = apiProvider.value;
    const key = apiKeyInput.value.trim();
    if (provider === "builtin" || !key) return null;

    const personaDesc =
      persona === "roast"
        ? "毒舌幽默的電競主播"
        : persona === "tutor"
        ? "親切好懂的統計系助教（講給外系同學聽）"
        : "幽默的數據偵探";

    const prompt = `你是一位${personaDesc}。請用繁體中文（約120字內，分2段）評論以下結果，讓全班大學生都聽得懂：
情境：${contextLabel}
官方單次機率：${pPct}%，抽了 ${n} 次，實際中 ${k} 次。
理論期望值：${stats.expected.toFixed(2)} 次，運氣 PR 值：${stats.midPR.toFixed(1)}，此結果發生機率(p-value)：${(stats.tailProb * 100).toFixed(2)}%，暗改懷疑指數：${stats.suspicionProb.toFixed(0)}%。`;

    try {
      if (provider === "gemini") {
        const res = await fetch(
          `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${encodeURIComponent(key)}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }),
          }
        );
        if (!res.ok) throw new Error("Gemini API error");
        const data = await res.json();
        return data?.candidates?.[0]?.content?.parts?.[0]?.text || null;
      }
      if (provider === "openai") {
        const res = await fetch("https://api.openai.com/v1/chat/completions", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${key}`,
          },
          body: JSON.stringify({
            model: "gpt-4o-mini",
            messages: [{ role: "user", content: prompt }],
            max_tokens: 260,
          }),
        });
        if (!res.ok) throw new Error("OpenAI API error");
        const data = await res.json();
        return data?.choices?.[0]?.message?.content || null;
      }
    } catch (err) {
      console.warn("External LLM fallback to builtin:", err);
      return null;
    }
    return null;
  }

  // --- Canvas Histogram + Exact Binomial Curve ---
  function buildBins(n, k, counts, pmf) {
    // Choose a clean window around non-zero mass + user's k so the chart is always readable
    let minBin = 0;
    let maxBin = n;
    if (n > 24) {
      let lo = 0;
      while (lo < n && counts[lo] === 0 && pmf[lo] < 0.001 && lo < k) lo++;
      let hi = n;
      while (hi > 0 && counts[hi] === 0 && pmf[hi] < 0.001 && hi > k) hi--;
      minBin = Math.max(0, Math.min(k, lo) - 1);
      maxBin = Math.min(n, Math.max(k, hi) + 1);
    }

    const span = maxBin - minBin + 1;
    const step = span > 28 ? Math.ceil(span / 24) : 1;
    const bins = [];
    for (let start = minBin; start <= maxBin; start += step) {
      const end = Math.min(maxBin, start + step - 1);
      let simCount = 0;
      let theoryCount = 0;
      for (let i = start; i <= end; i++) {
        simCount += counts[i];
        theoryCount += pmf[i] * 10000;
      }
      bins.push({
        start,
        end,
        label: start === end ? `${start}` : `${start}-${end}`,
        simCount,
        theoryCount,
        hasUser: k >= start && k <= end,
      });
    }
    return bins;
  }

  function drawChart(bins) {
    const dpr = window.devicePixelRatio || 1;
    const cssWidth = canvas.parentElement.clientWidth || 720;
    const cssHeight = 300;
    canvas.width = cssWidth * dpr;
    canvas.height = cssHeight * dpr;
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    const pad = { top: 34, right: 20, bottom: 44, left: 52 };
    const plotW = cssWidth - pad.left - pad.right;
    const plotH = cssHeight - pad.top - pad.bottom;

    const maxVal = Math.max(
      10,
      ...bins.map((b) => Math.max(b.simCount, b.theoryCount))
    ) * 1.15;

    // Gridlines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = '600 11px "Noto Sans TC", sans-serif';
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    const ticks = 4;
    for (let t = 0; t <= ticks; t++) {
      const val = (maxVal * t) / ticks;
      const y = pad.top + plotH - (val / maxVal) * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(`${Math.round(val)}人`, pad.left - 8, y);
    }

    // Bars
    const slotW = plotW / bins.length;
    const barW = Math.max(6, Math.min(44, slotW * 0.68));

    bins.forEach((b, idx) => {
      const cx = pad.left + idx * slotW + slotW / 2;
      const barH = (b.simCount / maxVal) * plotH;
      const x = cx - barW / 2;
      const y = pad.top + plotH - barH;
      b._rect = { x: cx - slotW / 2, y: pad.top, w: slotW, h: plotH, cx, topY: y };

      // Bar fill
      ctx.fillStyle = b.hasUser ? "#e11d48" : "#a5b4fc";
      ctx.beginPath();
      const r = Math.min(6, barW / 2, barH);
      ctx.moveTo(x, pad.top + plotH);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.lineTo(x + barW - r, y);
      ctx.quadraticCurveTo(x + barW, y, x + barW, y + r);
      ctx.lineTo(x + barW, pad.top + plotH);
      ctx.closePath();
      ctx.fill();

      // X-axis label (skip if too dense)
      const labelStep = bins.length > 16 ? 2 : 1;
      if (idx % labelStep === 0 || b.hasUser) {
        ctx.fillStyle = b.hasUser ? "#e11d48" : "#475569";
        ctx.font = b.hasUser
          ? '800 11px "Noto Sans TC", sans-serif'
          : '600 11px "Noto Sans TC", sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(b.label, cx, pad.top + plotH + 8);
      }
    });

    // Axis title
    ctx.fillStyle = "#64748b";
    ctx.font = '600 11px "Noto Sans TC", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("中獎次數 (k)", pad.left + plotW / 2, cssHeight - 2);

    // Exact Binomial Theory Curve
    if (bins.length > 1) {
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      bins.forEach((b, idx) => {
        const cx = pad.left + idx * slotW + slotW / 2;
        const ty = pad.top + plotH - (b.theoryCount / maxVal) * plotH;
        if (idx === 0) ctx.moveTo(cx, ty);
        else ctx.lineTo(cx, ty);
      });
      ctx.stroke();

      bins.forEach((b, idx) => {
        const cx = pad.left + idx * slotW + slotW / 2;
        const ty = pad.top + plotH - (b.theoryCount / maxVal) * plotH;
        ctx.fillStyle = "#1e293b";
        ctx.beginPath();
        ctx.arc(cx, ty, 3, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Draw user marker on top with white halo so it never collides with curve
    const userBin = bins.find((b) => b.hasUser);
    if (userBin && userBin._rect) {
      const theoryY = pad.top + plotH - (userBin.theoryCount / maxVal) * plotH;
      const anchorY = Math.min(userBin._rect.topY, theoryY);
      const labelY = Math.max(18, anchorY - 8);
      ctx.font = '800 12px "Noto Sans TC", sans-serif';
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.lineWidth = 4;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      ctx.strokeText("▼ 你在這", userBin._rect.cx, labelY);
      ctx.fillStyle = "#e11d48";
      ctx.fillText("▼ 你在這", userBin._rect.cx, labelY);
    }
  }

  // --- Web Speech API (AI 語音講評) ---
  let isSpeaking = false;

  function setSpeakButtonState(speaking) {
    isSpeaking = speaking;
    if (!speakBtn) return;
    speakBtn.textContent = speaking ? "⏹️ 停止朗讀" : "🔊 語音唸出來";
    speakBtn.classList.toggle("speaking", speaking);
  }

  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakButtonState(false);
  }

  function pickChineseVoice() {
    if (!("speechSynthesis" in window)) return null;
    const voices = window.speechSynthesis.getVoices();
    if (!voices.length) return null;
    return (
      voices.find((v) => /zh[-_]TW/i.test(v.lang)) ||
      voices.find((v) => /zh[-_]HK/i.test(v.lang)) ||
      voices.find((v) => /^zh/i.test(v.lang)) ||
      null
    );
  }

  function cleanTextForSpeech(text) {
    return text
      .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, "")
      .replace(/E\[X\]\s*=/g, "期望值等於 ")
      .replace(/p-value/gi, "p值")
      .replace(/\bPR\b/g, "PR值")
      .replace(/\bn\s*=/gi, "樣本數 ")
      .replace(/\bk\s*=/gi, "命中次數 ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function speakDiagnosis() {
    if (!("speechSynthesis" in window)) {
      nlpFeedback.textContent = "⚠️ 你的瀏覽器不支援語音朗讀功能（建議使用 Chrome / Edge / Safari）。";
      return;
    }
    const rawText = aiSpeech.innerText || "";
    const speechText = cleanTextForSpeech(rawText);
    if (!speechText) return;

    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(speechText);
    utter.lang = "zh-TW";

    const voice = pickChineseVoice();
    if (voice) utter.voice = voice;

    if (state.persona === "roast") {
      utter.rate = 1.12;
      utter.pitch = 1.08;
    } else if (state.persona === "detective") {
      utter.rate = 0.94;
      utter.pitch = 0.9;
    } else {
      utter.rate = 1.0;
      utter.pitch = 1.02;
    }

    utter.onstart = () => setSpeakButtonState(true);
    utter.onend = () => setSpeakButtonState(false);
    utter.onerror = () => setSpeakButtonState(false);

    setSpeakButtonState(true);
    window.speechSynthesis.speak(utter);
  }

  if ("speechSynthesis" in window && typeof window.speechSynthesis.onvoiceschanged !== "undefined") {
    window.speechSynthesis.onvoiceschanged = () => {
      pickChineseVoice();
    };
  }

  // --- Main Render Pipeline ---
  let renderToken = 0;
  async function updateAnalysis(options = {}) {
    const { autoSpeak = false } = options;
    const token = ++renderToken;
    const pPct = Math.min(99.9, Math.max(0.01, state.p));
    const p = pPct / 100;
    const n = Math.min(5000, Math.max(1, Math.round(state.n)));
    const k = Math.min(n, Math.max(0, Math.round(state.k)));

    state.p = pPct;
    state.n = n;
    state.k = k;

    // Sync hints
    const oneIn = Math.round(100 / pPct);
    fractionHint.textContent = pPct >= 50 ? `高機率` : `約 1 / ${oneIn}`;
    expectedMini.textContent = `理論期望 ${(n * p).toFixed(1)} 次`;

    const stats = computeExactStats(n, p, k);
    const counts = runMonteCarlo(n, p, stats.pmf, 10000);
    const bins = buildBins(n, k, counts, stats.pmf);

    state.simCounts = counts;
    state.bins = bins;
    state.lastStats = stats;

    // Update Verdict Card
    const tier = getTier(stats.midPR);
    verdictCard.className = `card verdict-card ${tier.cls}`;
    verdictEmoji.textContent = tier.emoji;
    verdictTitle.textContent = tier.title;
    prValue.textContent = stats.midPR.toFixed(1);
    verdictOneLiner.textContent = `在 10,000 個模擬玩家中，有 ${(stats.pExact * 100).toFixed(1)}% 的人剛好跟你一樣中 ${k} 次，你的整體運氣贏過約 ${stats.midPR.toFixed(1)}% 的人。`;

    // Update 4 Metrics
    metricExpected.textContent = `${stats.expected.toFixed(2)} 次`;
    metricActualSub.textContent = `你實際中 ${k} 次`;

    metricTailLabel.textContent = stats.isBelowMean ? "這麼衰的機率 (p-value)" : "這麼歐的機率 (p-value)";
    metricPValue.textContent = `${(stats.tailProb * 100).toFixed(2)}%`;
    metricAnalogy.textContent = formatAnalogy(stats.tailProb);

    const zSign = stats.zScore >= 0 ? "+" : "";
    metricZScore.textContent = `${zSign}${stats.zScore.toFixed(2)} σ`;
    metricZSub.textContent =
      Math.abs(stats.zScore) < 1.5
        ? "在正常隨機波動內"
        : Math.abs(stats.zScore) < 2.5
        ? "已經有點偏離平均囉"
        : "統計上極端稀有！";

    metricSuspicion.textContent = `${stats.suspicionProb.toFixed(0)}%`;
    metricSuspicionSub.textContent =
      stats.suspicionProb >= 75
        ? "貝氏警告：高度異常！"
        : stats.suspicionProb >= 45
        ? "貝氏觀察：略偏低，可再累積樣本"
        : "貝氏推論：無明顯暗改證據";

    chartDesc.textContent = `電腦剛模擬了 10,000 位「機率 ${pPct}%、各抽 ${n} 次」的玩家，平均中 ${stats.expected.toFixed(1)} 次：`;
    drawChart(bins);

    // AI Commentary (Builtin + optional live LLM)
    const builtin = buildBuiltinAICommentary(n, pPct, k, stats, state.contextLabel, state.persona);
    aiSpeech.innerHTML = `<p>${builtin.p1}</p><p>${builtin.p2}</p>`;
    mythText.textContent = builtin.myth;
    aiModeBadge.textContent = "內建智能 AI 引擎";

    if (apiProvider.value !== "builtin" && apiKeyInput.value.trim()) {
      aiModeBadge.textContent = "雲端 AI 生成中...";
      const liveText = await maybeCallExternalLLM(n, pPct, k, stats, state.contextLabel, state.persona);
      if (token !== renderToken) return;
      if (liveText) {
        const paragraphs = liveText
          .split(/\n+/)
          .map((s) => s.trim())
          .filter(Boolean)
          .map((s) => `<p>${s.replace(/</g, "&lt;")}</p>`)
          .join("");
        aiSpeech.innerHTML = paragraphs;
        aiModeBadge.textContent = apiProvider.value === "gemini" ? "Gemini 即時生成" : "OpenAI 即時生成";
      } else {
        aiModeBadge.textContent = "內建引擎（API 備援）";
      }
    }

    if (autoSpeak && autoVoiceToggle?.checked) {
      speakDiagnosis();
    }
  }

  // --- Sync Inputs ---
  function syncControlValues() {
    probInput.value = state.p;
    probSlider.value = Math.min(50, Math.max(0.1, state.p));
    trialsInput.value = state.n;
    trialsSlider.value = Math.min(500, Math.max(1, state.n));

    const maxK = state.n;
    hitsInput.max = maxK;
    hitsSlider.max = Math.min(maxK, Math.max(20, Math.ceil(state.n * (state.p / 100) * 4 + 10)));
    if (state.k > maxK) state.k = maxK;
    hitsInput.value = state.k;
    hitsSlider.value = Math.min(Number(hitsSlider.max), state.k);
  }

  function applyPreset(key, options = {}) {
    const preset = PRESETS[key];
    if (!preset) return;
    state.p = preset.p;
    state.n = preset.n;
    state.k = preset.k;
    state.contextLabel = preset.name;
    nlpInput.value = preset.nlp;
    nlpFeedback.textContent = `已帶入範例情境：「${preset.name}」（機率 ${preset.p}%｜${preset.n} 次｜中 ${preset.k} 次）`;
    syncControlValues();
    updateAnalysis(options);
  }

  // Event Listeners
  presetChips.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip");
    if (!btn) return;
    presetChips.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    applyPreset(btn.dataset.preset, { autoSpeak: true });
  });

  personaPills.addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    personaPills.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    state.persona = btn.dataset.persona;
    updateAnalysis({ autoSpeak: true });
  });

  function handleNLP() {
    const parsed = parseNaturalLanguage(nlpInput.value);
    if (!parsed || (parsed.p === null && parsed.n === null && parsed.k === null)) {
      nlpFeedback.textContent = "⚠️ 沒偵測到明確數字，請試著寫像：「機率 2%，抽 50 次中 0 次」";
      return;
    }
    if (parsed.p !== null) state.p = Math.min(99.9, Math.max(0.01, Number(parsed.p.toFixed(2))));
    if (parsed.n !== null) state.n = Math.min(5000, Math.max(1, parsed.n));
    if (parsed.k !== null) state.k = Math.min(state.n, Math.max(0, parsed.k));
    state.contextLabel = parsed.contextLabel;

    presetChips.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
    nlpFeedback.textContent = `✅ AI 解析完成：情境「${state.contextLabel}」｜機率 ${state.p}%｜共 ${state.n} 次｜中 ${state.k} 次`;
    syncControlValues();
    updateAnalysis({ autoSpeak: true });
  }

  nlpParseBtn.addEventListener("click", handleNLP);
  nlpInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") handleNLP();
  });

  probInput.addEventListener("input", () => {
    const v = parseFloat(probInput.value);
    if (!Number.isNaN(v)) {
      state.p = Math.min(99.9, Math.max(0.01, v));
      probSlider.value = Math.min(50, Math.max(0.1, state.p));
      updateAnalysis();
    }
  });
  probSlider.addEventListener("input", () => {
    state.p = parseFloat(probSlider.value);
    probInput.value = state.p;
    updateAnalysis();
  });

  trialsInput.addEventListener("input", () => {
    const v = parseInt(trialsInput.value, 10);
    if (!Number.isNaN(v)) {
      state.n = Math.min(5000, Math.max(1, v));
      syncControlValues();
      updateAnalysis();
    }
  });
  trialsSlider.addEventListener("input", () => {
    state.n = parseInt(trialsSlider.value, 10);
    syncControlValues();
    updateAnalysis();
  });

  hitsInput.addEventListener("input", () => {
    const v = parseInt(hitsInput.value, 10);
    if (!Number.isNaN(v)) {
      state.k = Math.min(state.n, Math.max(0, v));
      hitsSlider.value = Math.min(Number(hitsSlider.max), state.k);
      updateAnalysis();
    }
  });
  hitsSlider.addEventListener("input", () => {
    state.k = parseInt(hitsSlider.value, 10);
    hitsInput.value = state.k;
    updateAnalysis();
  });

  runBtn.addEventListener("click", () => updateAnalysis({ autoSpeak: true }));

  speakBtn.addEventListener("click", () => {
    if (isSpeaking) stopSpeaking();
    else speakDiagnosis();
  });

  autoVoiceToggle.addEventListener("change", () => {
    if (autoVoiceToggle.checked) {
      speakDiagnosis();
    } else {
      stopSpeaking();
    }
  });

  // Interactive Chart Tooltip
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const hit = state.bins.find((b) => b._rect && x >= b._rect.x && x <= b._rect.x + b._rect.w);
    if (!hit) {
      chartTooltip.classList.add("hidden");
      return;
    }
    const simPct = ((hit.simCount / 10000) * 100).toFixed(1);
    const theoryPct = ((hit.theoryCount / 10000) * 100).toFixed(1);
    chartTooltip.innerHTML = `
      <strong>中 ${hit.label} 次</strong> ${hit.hasUser ? "👈 你在這" : ""}<br/>
      模擬人數：${hit.simCount.toLocaleString()} 人 (${simPct}%)<br/>
      理論預期：${Math.round(hit.theoryCount).toLocaleString()} 人 (${theoryPct}%)
    `;
    chartTooltip.classList.remove("hidden");
    const tipX = Math.min(rect.width - 170, Math.max(8, x - 70));
    chartTooltip.style.left = `${tipX}px`;
    chartTooltip.style.top = `14px`;
  });

  canvas.addEventListener("mouseleave", () => {
    chartTooltip.classList.add("hidden");
  });

  window.addEventListener("resize", () => {
    if (state.bins.length) drawChart(state.bins);
  });

  // Boot
  applyPreset("gacha_unlucky");
})();
