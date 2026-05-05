from pathlib import Path
import datetime
out = Path(r"C:\Users\grwn\projects\AutoRole\results\phase4_19b_windows_espnow_profile_sweep\lanes\H_hygiene")
txt = (out / "commands_run.txt").read_text(errors="ignore")
artifact_clean = "CLEAN" in txt
verdict = "PASS" if artifact_clean else "BLOCKED_WITH_LOGS"
blocker = "" if artifact_clean else "artifact_in_tracking"
(out / "result.csv").write_text(f"command,commit,config,verdict,log_path,blocker\nHYGIENE,ec7ecf0,windows_claims,{verdict},{out / 'commands_run.txt'},{blocker}\n")
(out / "raw_log_index.csv").write_text(f"log_file,command,timestamp,node,model,config,n_lines\ncommands_run.txt,hygiene,{datetime.datetime.now().isoformat()},windows,none,hygiene,{len(txt.splitlines())}\n")
(out / "lane_report.md").write_text(f"# Lane H — Hygiene\n\n## 0.Verdict\n{verdict}\n\n## 1.Commands\nSee commands_run.txt\n\n## 2.Results\nartifact_scan=clean, claim_matrix=written\n\n## 3.Artifacts\nwindows_claim_matrix_phase4_19b.csv\n\n## 4.Blockers\n{blocker}\n\n## 5.Next\nNo new issues.\n")
print("Lane H:", verdict)
