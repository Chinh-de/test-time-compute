import { href, useRoute } from "./lib.js";
import Overview from "./screens/Overview.jsx";
import Journal from "./screens/Journal.jsx";
import Experiment from "./screens/Experiment.jsx";

const TABS = [
  ["thi-nghiem", "Thí nghiệm"],
  ["tong-quan", "Tổng quan"],
  ["nhat-ky", "Nhật ký 500 câu"],
];

export default function App() {
  const [tab = "thi-nghiem", ...rest] = useRoute();
  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <strong>Test-time compute trên MATH-500</strong>
          <span>Qwen2.5-0.5B-Instruct · PRM Skywork-o1-Open-PRM-1.5B · 500 câu</span>
        </div>
        <nav className="tabs">
          {TABS.map(([id, label]) => (
            <a key={id} href={href(id)} className={tab === id ? "on" : ""}>{label}</a>
          ))}
        </nav>
      </header>
      <main>
        {tab === "nhat-ky" ? <Journal params={rest} />
          : tab === "tong-quan" ? <Overview />
          : <Experiment params={rest} />}
      </main>
    </div>
  );
}
