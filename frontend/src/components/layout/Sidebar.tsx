import { HeartPulse } from "lucide-react";
import { NavLink } from "react-router-dom";
import { routes } from "@/routes";
import { cn } from "@/lib/utils";

/** Persistent 240px left sidebar. Nav labels 13px, icons 16px at stroke 1.5. */
export function Sidebar() {
  return (
    <aside className="w-60 shrink-0 border-r border-border bg-surface flex flex-col">
      <div className="h-14 flex items-center gap-2.5 px-4 border-b border-border">
        <HeartPulse size={18} strokeWidth={1.5} className="text-accent" />
        <div className="flex flex-col leading-tight">
          <span className="text-[13px] font-semibold tracking-tightheading text-text">
            Fetal Health CTG
          </span>
          <span className="text-[10px] uppercase tracking-section text-text-muted">
            Decision Support
          </span>
        </div>
      </div>

      <nav className="flex flex-col gap-0.5 p-2">
        {routes.map((route) => (
          <NavLink
            key={route.path}
            to={route.path}
            end={route.path === "/"}
            className={({ isActive }) =>
              cn(
                "flex items-center gap-2.5 rounded px-2.5 py-2 text-nav transition-colors duration-200 ease-out-clinical",
                isActive
                  ? "bg-surface-2 text-text"
                  : "text-text-muted hover:text-text hover:bg-surface-2",
              )
            }
          >
            {({ isActive }) => (
              <>
                <route.icon
                  size={16}
                  strokeWidth={1.5}
                  className={isActive ? "text-accent" : undefined}
                />
                {route.label}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      <div className="mt-auto p-3 border-t border-border">
        <span className="text-[10px] text-text-muted tabular">v1.0.0</span>
      </div>
    </aside>
  );
}
