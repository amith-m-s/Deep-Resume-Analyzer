const express = require("express");
const multer = require("multer");
const fs = require("fs");
const path = require("path");
const cors = require("cors");
const pdfParse = require("pdf-parse");
const { spawn } = require("child_process");
const { randomUUID } = require("crypto");
const { hasPdfSignature } = require("./upload-validation");
const { createUploadPath } = require("./upload-path");

const app = express();

const allowedOrigins = new Set(
  (process.env.CORS_ORIGINS ||
    "http://localhost:3000,https://deep-resume-analyzer.vercel.app")
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean)
);

const corsOptions = {
  origin: (origin, callback) => {
    if (!origin || allowedOrigins.has(origin)) return callback(null, true);
    return callback(new Error("Origin not allowed by CORS"));
  }
};

app.use(cors(corsOptions));
app.options("*", cors(corsOptions));
app.use(express.json({ limit: "2mb" }));

const uploadDir = path.join(__dirname, "uploads");
if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir);

function createUploadMiddleware(filePath) {
  return multer({
    storage: multer.diskStorage({
      destination: (req, file, cb) => cb(null, uploadDir),
      filename: (req, file, cb) => cb(null, path.basename(filePath))
    }),
    limits: { fileSize: 5 * 1024 * 1024 },
    fileFilter: (req, file, cb) => {
      if (file.mimetype !== "application/pdf") {
        return cb(new Error("Only PDF resumes are accepted"));
      }
      cb(null, true);
    }
  }).single("resume");
}

const SKILL_RULES = [
  { name: "Machine Learning", patterns: [/\bmachine learning\b/i, /\bml\b/i] },
  { name: "Deep Learning", patterns: [/\bdeep learning\b/i] },
  { name: "NLP", patterns: [/\bnlp\b/i, /\bnatural language processing\b/i] },
  { name: "REST API", patterns: [/\brest api(s)?\b/i, /\brestful api(s)?\b/i] },

  { name: "EDA", patterns: [/\beda\b/i, /\bexploratory data analysis\b/i] },
  { name: "Data Preprocessing", patterns: [/\bdata preprocessing\b/i, /\bpreprocess(?:ing)?\b/i] },
  { name: "Visualization", patterns: [/\bvisuali[sz]ation\b/i, /\bplot(?:ting)?\b/i] },
  { name: "Matplotlib", patterns: [/\bmatplotlib\b/i] },
  { name: "Statistics", patterns: [/\bstatistics\b/i, /\bstatistical\b/i] },
  { name: "Probability", patterns: [/\bprobability\b/i] },

  { name: "C++", patterns: [/\bc\+\+\b/i] },
  { name: "C#", patterns: [/\bc#\b/i] },
  { name: "Node.js", patterns: [/\bnode\.?js\b/i] },
  { name: "TypeScript", patterns: [/\btypescript\b/i] },
  { name: "JavaScript", patterns: [/\bjavascript\b/i] },
  { name: "Python", patterns: [/\bpython\b/i] },
  { name: "Java", patterns: [/\bjava\b/i] },
  { name: "React", patterns: [/\breact\b/i] },
  { name: "Express", patterns: [/\bexpress(?:\.js)?\b/i] },

  { name: "HTML", patterns: [/\bhtml5?\b/i] },
  { name: "CSS", patterns: [/\bcss3?\b/i] },

  { name: "MongoDB", patterns: [/\bmongodb\b/i] },
  { name: "MySQL", patterns: [/\bmysql\b/i] },
  { name: "PostgreSQL", patterns: [/\bpostgresql\b/i] },
  { name: "SQL", patterns: [/\bsql\b/i] },

  { name: "GitHub", patterns: [/\bgithub\b/i] },
  { name: "Git", patterns: [/\bgit\b/i] },

  { name: "Docker", patterns: [/\bdocker\b/i] },
  { name: "AWS", patterns: [/\baws\b/i, /\bamazon web services\b/i] },

  { name: "Flask", patterns: [/\bflask\b/i] },
  { name: "Django", patterns: [/\bdjango\b/i] },
  { name: "FastAPI", patterns: [/\bfastapi\b/i] },

  { name: "Pandas", patterns: [/\bpandas\b/i] },
  { name: "NumPy", patterns: [/\bnumpy\b/i] },
  { name: "Linux", patterns: [/\blinux\b/i] },

  { name: "OOP", patterns: [/\boop\b/i, /\bobject[- ]oriented programming\b/i] },
  { name: "DSA", patterns: [/\bdsa\b/i, /\bdata structures and algorithms\b/i, /\bdata structures & algorithms\b/i] },

  { name: "C", patterns: [/\bc\b(?!\s*[\+#])/i] }
];

const SEMANTIC_FALLBACK = {
  semanticScore: 0,
  topMatchedLines: [],
  model: "sentence-transformers/paraphrase-MiniLM-L3-v2",
  available: false,
  warning: "Semantic analysis could not be completed for this request. Keyword and ATS scoring still work."
};

function normalizeText(text) {
  return String(text || "").replace(/\s+/g, " ").trim();
}

function extractSkills(text) {
  const cleaned = normalizeText(text);
  const found = [];

  for (const rule of SKILL_RULES) {
    if (rule.patterns.some((pattern) => pattern.test(cleaned))) {
      found.push(rule.name);
    }
  }

  return [...new Set(found)];
}

function matchJob(resumeSkills, jobSkills) {
  const normalizedJobSkills = [...new Set(jobSkills)];

  if (!normalizedJobSkills.length) {
    return {
      matchedSkills: [],
      rawCoverageScore: 0,
      normalizedScore: 0,
      jaccardScore: 0
    };
  }

  const matchedSkills = normalizedJobSkills.filter((skill) => resumeSkills.includes(skill));
  const rawCoverage = matchedSkills.length / normalizedJobSkills.length;

  const precision = resumeSkills.length
    ? matchedSkills.length / resumeSkills.length
    : 0;

  const normalizedScore = Math.round(
    Math.max(0, Math.min(100, rawCoverage * 100))
  );

  const unionSize = new Set([...resumeSkills, ...normalizedJobSkills]).size || 1;
  const jaccardScore = Math.round((matchedSkills.length / unionSize) * 100);

  return {
    matchedSkills,
    rawCoverageScore: Math.round(rawCoverage * 100),
    normalizedScore,
    jaccardScore,
    precisionScore: Math.round(precision * 100)
  };
}

function calculateATSScore(keywordCoverageScore, semanticScore, jobSkillCount, jobDescriptionWords) {
  const richnessScore = Math.min(100, Math.round((jobSkillCount / 10) * 100));
  const lengthScore = Math.min(100, Math.round(jobDescriptionWords / 8));

  return Math.round(
    keywordCoverageScore * 0.45 +
    semanticScore * 0.25 +
    richnessScore * 0.20 +
    lengthScore * 0.10
  );
}

function predictRoleFromSkills(skills) {
  const has = (s) => skills.includes(s);

  if (has("Pandas") || has("NumPy") || has("EDA") || has("Statistics") || has("Probability")) {
    return "Data Analyst";
  }
  if (has("Machine Learning") || has("Deep Learning")) {
    return "Machine Learning Engineer";
  }
  if (has("React") && has("Node.js") && has("Express")) {
    return "Full Stack Developer";
  }
  if (has("Node.js") && has("Express")) {
    return "Backend Developer";
  }
  if (has("React")) {
    return "Frontend Developer";
  }
  if (has("Python") || has("Java") || has("C#") || has("C++") || has("SQL")) {
    return "Software Engineer";
  }
  return "General Software Role";
}

let pythonWorker = null;
let workerBuffer = "";
const pending = new Map();

function startPythonWorker() {
  const pythonCmd =
    process.env.PYTHON_CMD || (process.platform === "win32" ? "python" : "python3");

  const workerPath = path.join(__dirname, "ml", "worker.py");

  const child = spawn(pythonCmd, ["-u", workerPath], {
    cwd: __dirname,
    windowsHide: true,
    stdio: ["pipe", "pipe", "pipe"]
  });

  child.stdout.setEncoding("utf8");

  child.stdout.on("data", (chunk) => {
    workerBuffer += chunk;

    let idx;
    while ((idx = workerBuffer.indexOf("\n")) >= 0) {
      const line = workerBuffer.slice(0, idx).trim();
      workerBuffer = workerBuffer.slice(idx + 1);

      if (!line) continue;

      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        continue;
      }

      const item = pending.get(msg.id);
      if (!item) continue;

      clearTimeout(item.timer);
      pending.delete(msg.id);

      if (msg.ok) {
        item.resolve(msg.result);
      } else {
        item.resolve(SEMANTIC_FALLBACK);
      }
    }
  });

  child.stderr.on("data", (data) => {
    const text = data.toString().trim();
    if (text) console.error(`[python-worker] ${text}`);
  });

  child.on("exit", () => {
    pythonWorker = null;
    for (const [, item] of pending) {
      clearTimeout(item.timer);
      item.resolve(SEMANTIC_FALLBACK);
    }
    pending.clear();

    setTimeout(() => {
      if (!pythonWorker) startPythonWorker();
    }, 1000);
  });

  pythonWorker = child;
}

function runDeepLearningAnalysis(resumeText, jobDescription, timeoutMs = 60000) {
  return new Promise((resolve) => {
    if (!pythonWorker) startPythonWorker();

    const id = randomUUID();

    const timer = setTimeout(() => {
      pending.delete(id);
      resolve(SEMANTIC_FALLBACK);
    }, timeoutMs);

    pending.set(id, { resolve, timer });

    try {
      pythonWorker.stdin.write(
        JSON.stringify({
          id,
          resume_text: resumeText,
          job_description: jobDescription
        }) + "\n"
      );
    } catch {
      clearTimeout(timer);
      pending.delete(id);
      resolve(SEMANTIC_FALLBACK);
    }
  });
}

app.get("/", (req, res) => {
  res.json({ message: "Deep Resume Analyzer backend is running" });
});

app.get("/health", (req, res) => {
  res.json({ ok: true, pythonWorker: !!pythonWorker });
});

app.post("/upload", (req, res) => {
  const filePath = createUploadPath(uploadDir);

  createUploadMiddleware(filePath)(req, res, async (uploadError) => {
    if (uploadError) {
      try {
        if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
      } catch {}

      if (uploadError.code === "LIMIT_FILE_SIZE") {
        return res.status(413).json({ message: "Resume must be 5 MB or smaller" });
      }
      if (uploadError.message === "Only PDF resumes are accepted") {
        return res.status(400).json({ message: uploadError.message });
      }

      console.error("UPLOAD ERROR:", uploadError);
      return res.status(500).json({ message: "Unable to process the uploaded file. Please try again." });
    }

    try {
      if (!req.file) return res.status(400).json({ message: "No file uploaded" });

      const jobDescription = normalizeText(req.body.jobDescription);
      if (!jobDescription) {
        return res.status(400).json({ message: "Job description is required" });
      }

      const fileBuffer = fs.readFileSync(filePath);
      if (!hasPdfSignature(fileBuffer)) {
        return res.status(400).json({ message: "Uploaded file does not appear to be a valid PDF" });
      }

      let parsed;
      try {
        parsed = await pdfParse(fileBuffer);
      } catch {
        return res.status(400).json({ message: "The uploaded file could not be parsed as a PDF" });
      }
      const resumeText = normalizeText(parsed.text);

      const resumeSkills = extractSkills(resumeText);
      const jobSkills = extractSkills(jobDescription);

      const jobMatch = matchJob(resumeSkills, jobSkills);
      const semantic = await runDeepLearningAnalysis(resumeText, jobDescription);

      const semanticScore = semantic.semanticScore || 0;
      const keywordMatchScore = jobMatch.normalizedScore;
      const atsScore = calculateATSScore(
        jobMatch.rawCoverageScore,
        semanticScore,
        jobSkills.length,
        jobDescription.split(/\s+/).filter(Boolean).length
      );

      const overallScore = Math.round(
        semanticScore * 0.45 +
        atsScore * 0.35 +
        keywordMatchScore * 0.20
      );

      const suggestions = jobSkills.filter((skill) => !resumeSkills.includes(skill));

      const jobInsights = {
        detectedSkillCount: jobSkills.length,
        isGeneric: jobSkills.length < 3,
        warning:
          jobSkills.length < 3
            ? "This job description appears generic or non-technical. Add more technical keywords for better scoring."
            : ""
      };

      const resumeRoleFromSkills = predictRoleFromSkills(resumeSkills);
      const jobRoleFromSkills = predictRoleFromSkills(jobSkills);

      res.json({
        message: "Resume processed",
        atsScore,
        keywordMatchScore,
        keywordCoverageScore: jobMatch.rawCoverageScore,
        overallScore,
        skills: resumeSkills,
        jobSkills,
        suggestions,
        jobMatch,
        rolePrediction: {
          predictedFromResume: semantic.rolePrediction?.resume?.role || resumeRoleFromSkills,
          predictedFromJob: semantic.rolePrediction?.job?.role || jobRoleFromSkills,
          resumeConfidence: semantic.rolePrediction?.resume?.confidence ?? 0,
          jobConfidence: semantic.rolePrediction?.job?.confidence ?? 0
        },
        jobInsights,
        deepLearning: {
          semanticScore,
          topMatchedLines: semantic.topMatchedLines || [],
          model: semantic.model || "sentence-transformers/paraphrase-MiniLM-L3-v2",
          available: semantic.available !== false,
          warning: semantic.warning || ""
        },
        stats: {
          resumeWords: resumeText ? resumeText.split(/\s+/).length : 0,
          jobDescriptionWords: jobDescription.split(/\s+/).length
        },
        text: parsed.text
      });
    } catch (error) {
      console.error("ERROR:", error);
      res.status(500).json({
        message: "Unable to process the resume. Please try again."
      });
    } finally {
      try {
        if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
      } catch {}
    }
  });
});

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  startPythonWorker();
  console.log(`Server started on port ${PORT}`);
});