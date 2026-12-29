import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import App from "./App";

describe("App", () => {
  it("renders MIDAD / ROCKET-PPO header", () => {
    render(<App />);
    expect(screen.getByText(/FLIGHT SIM \/ PPO/i)).toBeInTheDocument();
  });
});
