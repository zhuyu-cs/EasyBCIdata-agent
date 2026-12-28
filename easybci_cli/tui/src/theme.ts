/**
 * Semantic theme tokens aligned with easybci_cli/ui_theme.py and easybci_web/src/index.css.
 * Respects NO_COLOR and uses restrained slate + soft sky-blue/cyan accents (zero yellow boxes).
 */

export const NO_COLOR = Boolean(process.env.NO_COLOR && process.env.NO_COLOR !== "0");

export const THEME = {
  textPrimary: NO_COLOR ? undefined : "#E5E7EB",
  textSecondary: NO_COLOR ? undefined : "#9CA3AF",
  textMuted: NO_COLOR ? undefined : "#6B7280",
  accent: NO_COLOR ? undefined : "#60A5FA",
  accentAlt: NO_COLOR ? undefined : "#818CF8",
  accentCyan: NO_COLOR ? undefined : "#38BDF8",
  border: NO_COLOR ? undefined : "#4B5563",
  borderFocus: NO_COLOR ? undefined : "#60A5FA",
  success: NO_COLOR ? undefined : "#34D399",
  warning: NO_COLOR ? undefined : "#FBBF24",
  error: NO_COLOR ? undefined : "#F87171",
  logoCyan1: NO_COLOR ? undefined : "#00FFFF",
  logoCyan2: NO_COLOR ? undefined : "#00E5FF",
  logoCyan3: NO_COLOR ? undefined : "#00BCD4",
} as const;

export const SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"] as const;

export const EASYBCI_LOGO_LINES: ReadonlyArray<{ text: string; color?: string }> = [
  { text: "███████╗ █████╗ ███████╗██╗   ██╗    ██████╗  ██████╗██╗", color: THEME.logoCyan1 },
  { text: "██╔════╝██╔══██╗██╔════╝╚██╗ ██╔╝    ██╔══██╗██╔════╝██║", color: THEME.logoCyan1 },
  { text: "█████╗  ███████║███████╗ ╚████╔╝     ██████╔╝██║     ██║", color: THEME.logoCyan2 },
  { text: "██╔══╝  ██╔══██║╚════██║  ╚██╔╝      ██╔══██╗██║     ██║", color: THEME.logoCyan2 },
  { text: "███████╗██║  ██║███████║   ██║       ██████╔╝╚██████╗██║", color: THEME.logoCyan3 },
  { text: "╚══════╝╚═╝  ╚═╝╚══════╝   ╚═╝       ╚═════╝  ╚═════╝╚═╝", color: THEME.logoCyan3 },
];

export const EASYBCI_CADUCEUS_LINES: ReadonlyArray<{ text: string; color?: string }> = [
  { text: "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣀⣤⣤⣶⣶⣤⣤⣀⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀", color: NO_COLOR ? undefined : "#6200EA" },
  { text: "⠀⠀⠀⠀⠀⠀⠀⠀⠀⣠⣴⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣦⣄⡀⠀⠀⠀⠀⠀⠀", color: NO_COLOR ? undefined : "#6200EA" },
  { text: "⠀⠀⠀⠀⠀⠀⢀⣴⣿⣿⣿⣿⣿⣿⣿⡿⠿⠛⠻⠿⢿⣿⣿⣿⣿⣿⣿⣦⡀⠀⠀⠀⠀", color: NO_COLOR ? undefined : "#7C4DFF" },
  { text: "⠀⠀⠀⠀⠀⣠⣿⣿⣿⣿⣿⡿⠟⠉⠀⢀⣀⣠⣄⣄⣀⠀⠈⠛⢿⣿⣿⣿⣿⣷⣄⠀⠀⠀", color: NO_COLOR ? undefined : "#7C4DFF" },
  { text: "⠀⠀⠀⠀⣼⣿⣿⣿⣿⠟⠉⢀⣤⣾⣿⣿⣿⣿⣿⣿⣿⣿⣷⣦⣀⠉⠻⣿⣿⣿⣿⣧⠀⠀", color: NO_COLOR ? undefined : "#651FFF" },
  { text: "⠀⠀⠀⣼⣿⣿⣿⡿⠁⢀⣴⣿⣿⣿⣿⠿⠛⠛⠛⠿⢿⣿⣿⣿⣿⣷⣄⠈⢿⣿⣿⣿⣧⠀", color: NO_COLOR ? undefined : "#651FFF" },
  { text: "⠀⠀ ⢰⣿⣿⣿⣿⠁⢠⣿⣿⣿⡿⠋⠁⠀⠀⣀⣤⣄⣀⡈⠻⣿⣿⣿⣷⡄⠈⣿⣿⣿⣿⡆", color: NO_COLOR ? undefined : "#448AFF" },
  { text: "⠀⠀ ⢸⣿⣿⣿⡏⠀⣿⣿⣿⣿⠁⠀⣠⣾⣿⣿⣿⣿⣿⣿⣶⣤⣉⠿⣿⣿⠀⢹⣿⣿⣿⡇", color: NO_COLOR ? undefined : "#448AFF" },
  { text: "⠀ ⠀⢸⣿⣿⣿⡇⠀⣿⣿⣿⣿⠀⢸⣿⣿⣿⣿⠁⠀⠀⠉⠛⢿⣿⣿⣿⣿⠀⢸⣿⣿⣿⡇", color: NO_COLOR ? undefined : "#2979FF" },
  { text: "⠀⠀ ⠈⣿⣿⣿⣷⠀⠹⣿⣿⣿⣧⡀⠻⣿⣿⣿⣷⣦⣀⠀⠀⠀⠉⠛⠿⣿⠀⣼⣿⣿⣿⠇", color: NO_COLOR ? undefined : "#2962FF" },
  { text: "⠀⠀ ⠀⢻⣿⣿⣿⣷⡀⠙⢿⣿⣿⣿⣷⣦⣄⡙⠛⠿⣿⣿⣿⣶⣶⣤⣤⣀⢀⣾⣿⣿⡟⠀", color: NO_COLOR ? undefined : "#00B0FF" },
  { text: "⠀⠀ ⠀⠀⠻⣿⣿⣿⣿⣦⣀⠈⠛⠿⣿⣿⣿⣿⣿⣶⣶⣤⣤⣉⣉⣙⠛⠻⣠⣿⣿⠟⠀⠀", color: NO_COLOR ? undefined : "#00E5FF" },
  { text: "⠀⠀⠀ ⠀⠀⠈⠛⢿⣿⣿⣿⣿⣶⣤⣄⣈⣉⠛⠛⠿⠿⢿⣿⣿⣿⣿⣿⣿⡿⠛⠁⠀⠀⠀", color: NO_COLOR ? undefined : "#18FFFF" },
  { text: "⠀⠀⠀⠀ ⠀⠀⠀⠀⠉⠛⠿⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣶⣶⣶⡿⠿⠛⠉⠀⠀⠀⠀⠀⠀", color: NO_COLOR ? undefined : "#00B8D4" },
  { text: "⠀⠀⠀⠀ ⠀⠀⠀⠀⠀⠀⠀⠀⠀⠘⠛⠛⠛⠛⠛⠛⠛⠛⠛⠃⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀", color: NO_COLOR ? undefined : "#0097A7" },
];
