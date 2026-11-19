"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/score", label: "Score Patient" },
  { href: "/bulk", label: "Bulk Upload" },
  { href: "/models", label: "Model Comparison" },
  { href: "/fairness", label: "Fairness & Drift" },
  { href: "/audit", label: "Audit Trail" },
  { href: "/about", label: "About" },
] as const;

export function Nav() {
  const pathname = usePathname();

  return (
    <nav
      aria-label="Primary"
      className="border-b border-rule bg-navy px-5 py-4 md:min-h-screen md:w-60 md:shrink-0 md:border-b-0 md:border-r md:px-5 md:py-6"
    >
      <Link
        href="/score"
        className="block font-serif text-lg leading-tight font-semibold text-white"
      >
        Readmission
        <br />
        Risk Predictor
      </Link>
      <ul className="mt-4 flex flex-wrap gap-1 md:mt-8 md:flex-col md:gap-0.5">
        {LINKS.map((link) => {
          const active = pathname === link.href;
          return (
            <li key={link.href}>
              <Link
                href={link.href}
                aria-current={active ? "page" : undefined}
                className={`block rounded px-3 py-2 text-sm transition-colors ${
                  active
                    ? "bg-white/15 font-medium text-white"
                    : "text-white/80 hover:bg-white/10 hover:text-white"
                }`}
              >
                {link.label}
              </Link>
            </li>
          );
        })}
      </ul>
      {/* white/45 measured 4.29:1 against navy at 11px; AA needs 4.5:1. */}
      <p className="mt-6 hidden text-[11px] leading-relaxed text-white/65 md:block">
        Decision support only. Not a clinical order.
      </p>
    </nav>
  );
}
