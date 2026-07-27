/**
 * Typed client for the fieldsolver API.
 *
 * Types mirror `src/fieldsolver/api/schemas.py`. Everything crossing this boundary
 * is **SI** — metres and hertz — exactly as inside the solver. Formatting for
 * display happens in `format.ts` and nowhere else; converting units at the
 * serialisation boundary is how a solver silently becomes wrong by a factor of 25.4.
 */

export interface Polygon {
  vertices: [number, number][];
  area: number;
  centroid: [number, number];
}

export interface Conductor {
  name: string;
  role: "signal" | "reference";
  polygon: Polygon;
  conductor: string;
  roughness: string;
  is_causal_roughness: boolean;
  top_width: number;
  bottom_width: number;
  thickness: number;
}

export interface Dielectric {
  name: string;
  polygon: Polygon;
  dk: number;
  df: number;
  dk_in_plane: number;
  anisotropy_ratio: number;
}

export interface Layer {
  name: string;
  kind: string;
  is_metal: boolean;
  thickness: number;
  y_bottom: number;
  y_top: number;
  dk: number | null;
  df: number | null;
  material: string | null;
}

export interface StackupResponse {
  name: string;
  total_thickness: number;
  copper_count: number;
  layers: Layer[];
  notes: string[];
}

export type Structure =
  | "microstrip"
  | "stripline"
  | "differential_pair"
  | "coplanar_waveguide";

export interface CrossSectionRequest {
  path: string;
  structure: Structure;
  signal_layer: string;
  width: number;
  spacing?: number | null;
  gap?: number | null;
  etch_factor?: number | null;
  plating_thickness?: number;
  roughness_sphere_radius?: number | null;
  solder_mask?: boolean;
  domain_width?: number | null;
  frequency?: number;
}

export interface CrossSectionResponse {
  name: string;
  structure: string;
  frequency: number;
  n_signals: number;
  bounds: [number, number, number, number];
  conductors: Conductor[];
  dielectrics: Dielectric[];
  stackup: StackupResponse;
  warnings: string[];
}

export interface Laminate {
  key: string;
  name: string;
  dk: number;
  df: number;
  f_hz: number;
  anisotropy_ratio: number;
  note: string;
}

export interface Dispersion {
  name: string;
  frequencies: number[];
  dk: number[];
  df: number[];
  dk_in_plane: number[];
  is_causal: boolean;
}

/** An API error carrying the server's explanation, which is written to be read. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });

  if (!response.ok) {
    // FastAPI puts the readable message in `detail`; pydantic puts a list there.
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body.detail)) {
        detail = body.detail
          .map((item: { loc?: unknown[]; msg?: string }) =>
            `${(item.loc ?? []).slice(1).join(".")}: ${item.msg ?? "invalid"}`,
          )
          .join("; ");
      }
    } catch {
      /* keep the status line */
    }
    throw new ApiError(response.status, detail);
  }

  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; version: string }>("/api/health"),

  laminates: () => request<Laminate[]>("/api/laminates"),

  dispersion: (key: string, points = 120) =>
    request<Dispersion>(
      `/api/dispersion?key=${encodeURIComponent(key)}&points=${points}`,
    ),

  stackup: (path: string) =>
    request<StackupResponse>("/api/stackup", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),

  crossSection: (payload: CrossSectionRequest) =>
    request<CrossSectionResponse>("/api/cross-section", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
