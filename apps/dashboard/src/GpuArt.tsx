/** Drawn for this app: shows the kind of card, not a product photo. */
export function GpuArt({ name }: { name: string }) {
  const n = name.toUpperCase();
  const kind = /RTX|GTX|GEFORCE|QUADRO/.test(n) ? "fans" : /A100|H100|H200|V100|P100|B200|A40|L40|TPU/.test(n) ? "long" : /T4|L4|P4|TESLA|A10/.test(n) ? "short" : "chip";
  const model = name.replace(/nvidia|tesla|geforce/gi, "").replace(/-.*$/, "").trim().slice(0, 12) || name.slice(0, 12);
  const label = (x: number, y: number) => <text x={x} y={y} textAnchor="middle" fontSize={13} fontWeight={700} fill="#f2f2f2">{model}</text>;
  const body = kind === "chip" ? <>
    {Array.from({ length: 8 }, (_, i) => <g key={i} fill="#b08d3c"><rect x={47 + i * 8.5} y={6} width={4} height={74} /><rect x={42} y={11 + i * 8.2} width={76} height={4} /></g>)}
    <rect x={46} y={10} width={68} height={66} rx={5} fill="#2c3136" /><rect x={54} y={18} width={52} height={50} rx={3} fill="#454c53" />{label(80, 47)}</>
    : (() => {
      const [x, w] = kind === "short" ? [28, 104] : [8, 144], top = kind === "short" ? 24 : 16, h = kind === "short" ? 40 : 52;
      return <>
        <rect x={x - 5} y={top - 6} width={5} height={h + 14} rx={1} fill="#9aa1a8" />
        <rect x={x + 16} y={top + h} width={w * .5} height={6} fill="#b08d3c" />
        <rect x={x} y={top} width={w} height={h} rx={3} fill="#2c3136" />
        {kind === "fans" ? [x + 34, x + w - 34].map((cx) => <g key={cx} transform={`translate(${cx} ${top + h / 2})`}>
          <circle r={21} fill="#1d2125" stroke="#596068" />{Array.from({ length: 7 }, (_, i) => <path key={i} transform={`rotate(${i * 51.4})`} d="M0 -5 Q9 -12 4 -19 L-3 -19 Q1 -11 0 -5" fill="#596068" />)}<circle r={5} fill="#7d858d" /></g>)
          : <>{Array.from({ length: Math.floor((w - 12) / 5) }, (_, i) => <rect key={i} x={x + 7 + i * 5} y={top + 5} width={2} height={h - 10} fill="#4b5259" />)}
            <rect x={x + w / 2 - 34} y={top + h / 2 - 11} width={68} height={22} rx={2} fill="#2f6f3e" /></>}
        {kind === "fans" ? <text x={80} y={85} textAnchor="middle" fontSize={11} fontWeight={600} fill="var(--ink-2)">{model}</text> : label(x + w / 2, top + h / 2 + 5)}
      </>;
    })();
  return <svg viewBox="0 0 160 90" className="h-20 w-36 shrink-0" role="img" aria-label={`Illustration: ${name}`}>{body}</svg>;
}
