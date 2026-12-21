import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { api } from "../api/client";
import type { PlayerComparison, PlayerSummary } from "../types";

const FIELDS = [
  ["Minutes", "Minutes played"],
  ["Goals", "Goals"],
  ["Assists", "Assists"],
  ["Goals_per90", "Goals per 90"],
  ["Assists_per90", "Assists per 90"],
  ["Shots_per90", "Shots per 90"],
  ["Passes_pct", "Pass completion"],
  ["Tackles_per90", "Tackles per 90"],
] as const;

function format(value: number | null | undefined, key: string) {
  if (typeof value !== "number") return "—";
  const result = value.toLocaleString("en-GB", { maximumFractionDigits: 2 });
  return key.endsWith("_pct") ? result + "%" : result;
}

export function Compare() {
  const [params, setParams] = useSearchParams();
  const left = params.get("left") ?? "Bukayo Saka";
  const right = params.get("right") ?? "Mohamed Salah";
  const [draftLeft, setDraftLeft] = useState(left);
  const [draftRight, setDraftRight] = useState(right);
  const [players, setPlayers] = useState<PlayerSummary[]>([]);
  const [listError, setListError] = useState("");
  const [data, setData] = useState<PlayerComparison | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    api.playerList().then((list) => {
      if (active) setPlayers([...list].sort((a, b) => a.name.localeCompare(b.name)));
    }).catch(() => {
      if (active) setListError("The player list could not load. Refresh to try again.");
    });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    setDraftLeft(left);
    setDraftRight(right);
    setData(null);
    setError("");
    const request = new AbortController();
    api.comparePlayers(left, right, request.signal).then((result) => {
      if (!request.signal.aborted) setData(result);
    }).catch((reason: Error) => {
      if (!request.signal.aborted) setError(reason.message);
    });
    return () => request.abort();
  }, [left, right]);

  const choices = (selected: string, other: string) => (
    <>
      {!players.some((player) => player.name === selected) && <option value={selected}>{selected}</option>}
      {players.map((player) => (
        <option key={player.name} value={player.name} disabled={player.name === other}>
          {player.name} · {player.club}
        </option>
      ))}
    </>
  );

  return (
    <section className="shell snapshot-compare">
      <div className="snapshot-compare__intro">
        <span className="section__eyebrow">Premier League · 2024/25</span>
        <h1>Compare players</h1>
        <p>Look up season totals and per-90 rates from the Halfspace snapshot. Ready without a model key.</p>
      </div>
      <form className="snapshot-compare__form" onSubmit={(event) => {
        event.preventDefault();
        setParams({ left: draftLeft, right: draftRight });
      }}>
        <label>
          First player
          <select value={draftLeft} onChange={(event) => setDraftLeft(event.target.value)}>
            {choices(draftLeft, draftRight)}
          </select>
        </label>
        <label>
          Second player
          <select value={draftRight} onChange={(event) => setDraftRight(event.target.value)}>
            {choices(draftRight, draftLeft)}
          </select>
        </label>
        <button className="button button--primary" disabled={!players.length || draftLeft === draftRight}>
          Compare
        </button>
      </form>
      {listError && <p role="alert">{listError}</p>}
      {error && <p role="alert">{error}</p>}
      {!error && !data && <p role="status">Loading snapshot stats…</p>}
      {data && (
        <>
          <div className="snapshot-compare__table-wrap">
            <table className="snapshot-compare__table">
              <caption className="snapshot-compare__caption">Season snapshot · {data.season}</caption>
              <thead><tr>
                <th scope="col">Statistic</th>
                {data.players.map((player) => (
                  <th scope="col" key={player.player}>
                    <strong>{player.player}</strong>
                    <span>{[player.club, player.position_label].filter(Boolean).join(" · ")}</span>
                  </th>
                ))}
              </tr></thead>
              <tbody>{FIELDS.map(([key, label]) => (
                <tr key={key}>
                  <th scope="row">{label}</th>
                  {data.players.map((player) => (
                    <td key={player.player}>{format(player.stats[key], key)}</td>
                  ))}
                </tr>
              ))}</tbody>
            </table>
          </div>
          <div className="snapshot-compare__foot">
            <span>Tracked matches in the snapshot only. Per-90 values adjust for minutes played.</span>
            <Link to={"/ask?q=" + encodeURIComponent("Compare " + data.players[0].player + " and " + data.players[1].player)}>
              Explore with Ask →
            </Link>
          </div>
        </>
      )}
    </section>
  );
}
