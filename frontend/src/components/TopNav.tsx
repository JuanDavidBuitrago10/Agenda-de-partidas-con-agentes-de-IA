import { Moon, PanelLeft, PanelRight, Sun } from "lucide-react";
import { Toggle } from "radix-ui";
import type { Theme } from "../hooks/useTheme";
import { Button } from "./ui/Button";

interface Props {
  theme: Theme;
  onToggleTheme: () => void;
  meetingsSummary: string;
  showConversations: boolean;
  showStories: boolean;
  onToggleConversations: () => void;
  onToggleStories: () => void;
}

export function TopNav(props: Props) {
  const dark = props.theme === "dark";
  return (
    <header className="flex h-14 shrink-0 items-center gap-2 border-b border-border bg-surface px-3">
      <Button
        variant="ghost"
        onClick={props.onToggleConversations}
        aria-expanded={props.showConversations}
        aria-controls="conversations"
        title="Mostrar u ocultar las conversaciones"
      >
        <PanelLeft className="size-5" aria-hidden />
        <span className="sr-only">Conversaciones</span>
      </Button>
      <a href="#/" className="text-lg font-semibold text-text">
        QA de historias
      </a>
      <span className="hidden text-sm text-text-muted sm:inline">{props.meetingsSummary}</span>

      <div className="ml-auto flex items-center gap-2">
        <Toggle.Root
          pressed={dark}
          onPressedChange={props.onToggleTheme}
          aria-label={dark ? "Cambiar a tema claro" : "Cambiar a tema oscuro"}
          title={dark ? "Tema claro" : "Tema oscuro"}
          className="inline-flex size-9 items-center justify-center rounded-lg bg-primary text-white transition-colors hover:bg-primary-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
        >
          {dark ? <Sun className="size-5" aria-hidden /> : <Moon className="size-5" aria-hidden />}
        </Toggle.Root>
        <Button
          variant="ghost"
          onClick={props.onToggleStories}
          aria-expanded={props.showStories}
          aria-controls="stories"
          title="Mostrar u ocultar las historias"
        >
          <PanelRight className="size-5" aria-hidden />
          <span className="sr-only">Historias</span>
        </Button>
      </div>
    </header>
  );
}
