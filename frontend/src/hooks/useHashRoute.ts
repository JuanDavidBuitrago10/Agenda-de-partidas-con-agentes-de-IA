import { useEffect, useState } from "react";

// The address-bar route (#/historias/<id>) is what the person sees: it stays in Spanish.
const STORY_ROUTE = /^\/historias\/([^/]+)$/;

export function storyHref(id: string): string {
  return `#/historias/${encodeURIComponent(id)}`;
}

/** The story open in the side panel, from the hash; null shows the list. */
export function useOpenStory(): string | null {
  const read = () => {
    const match = STORY_ROUTE.exec(location.hash.replace(/^#/, "") || "/");
    return match?.[1] ? decodeURIComponent(match[1]) : null;
  };
  const [storyId, setStoryId] = useState(read);
  useEffect(() => {
    const onChange = () => setStoryId(read());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return storyId;
}
