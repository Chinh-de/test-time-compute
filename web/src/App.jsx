import Voting from "./screens/Voting.jsx";
import Duel from "./screens/Duel.jsx";
import Curves from "./screens/Curves.jsx";
import Cascade from "./screens/Cascade.jsx";

export default function App() {
  return (
    <div className="app">
      <header className="hero">
        <h1>Model nhỏ nghĩ lâu hơn có giỏi hơn không?</h1>
        <p>Tái lập Snell và cộng sự (2024) trên 500 câu toán MATH-500: Qwen2.5-0.5B sinh nhiều lời giải, một PRM chấm điểm từng bước.</p>
        <nav>
          <a href="#b1">1. Một câu hỏi</a>
          <a href="#b0">Thử thách</a>
          <a href="#b2">2. Kết quả</a>
          <a href="#b3">3. Cải tiến</a>
        </nav>
      </header>
      <section id="b1"><Voting /></section>
      <section id="b0"><Duel /></section>
      <section id="b2"><Curves /></section>
      <section id="b3"><Cascade /></section>
    </div>
  );
}
