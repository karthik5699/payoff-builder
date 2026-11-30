import highsLoader, { type LegacyHighs } from "highs";
import highsWasmUrl from "highs/runtime?url";
import { fitWithHighsWasm } from "./milp";
import type { FitRequest, FitResponse, OptionChain } from "./types";

let highsPromise: Promise<LegacyHighs> | null = null;

function getHighs(): Promise<LegacyHighs> {
  if (!highsPromise) {
    highsPromise = highsLoader({
      locateFile: () => highsWasmUrl,
    });
  }
  return highsPromise;
}

export interface WorkerRequest {
  jobId: number;
  chain: OptionChain;
  req: FitRequest;
}

export interface WorkerResponse {
  jobId: number;
  result?: FitResponse;
  error?: string;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const { jobId, chain, req } = event.data;
  try {
    const highs = await getHighs();
    const result = fitWithHighsWasm(highs, chain, req);
    const msg: WorkerResponse = { jobId, result };
    self.postMessage(msg);
  } catch (err) {
    const msg: WorkerResponse = {
      jobId,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(msg);
  }
};
