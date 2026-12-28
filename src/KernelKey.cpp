// Copyright (C) Mihai Preda and George Woltman

#include "KernelKey.h"
#include "Sha3Hash.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <charconv>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>

using namespace std;

namespace {

// The walk can't go on:  hash() returns no key
struct GiveUp {};

bool isIdentStart(char c) { return isalpha((unsigned char) c) || c == '_'; }
bool isIdentChar(char c) { return isalnum((unsigned char) c) || c == '_'; }
bool isBlank(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v'; }

// Names whose value only the compiler knows, unless an option or the source defines them.  Everything else that is not defined is 0 in an #if.
bool isCompilerName(string_view name) {
  return name.starts_with("__") || name.starts_with("cl_") || name.starts_with("CL_") || name.starts_with("M_") || name.starts_with("FP_")
      || (name.size() > 1 && name[0] == '_' && isupper((unsigned char) name[1]))
      || name == "CUDA_BACKEND" || name == "METAL_BACKEND" || name == "NVRTC_ZERO_FIX" || name == "PRPLL_DEVICE_FENCE";
}

struct Token {
  enum Kind : u8 { IDENT, NUMBER, PUNCT, OTHER } kind;
  string_view text;
  u32 sym = 0;           // of an IDENT
};

// The translation phases before the directives:  splice the continued lines, then turn each comment into a space
string spliceAndStrip(string_view src) {
  string spliced;
  spliced.reserve(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    if (src[i] == '\\') {
      size_t j = i + 1;
      while (j < src.size() && isBlank(src[j])) { ++j; }     // the compilers allow blanks between the backslash and the newline
      if (j < src.size() && src[j] == '\n') { i = j; continue; }
    }
    spliced += src[i];
  }

  string out;
  out.reserve(spliced.size());
  for (size_t i = 0; i < spliced.size();) {
    char const c = spliced[i];
    if (c == '/' && i + 1 < spliced.size() && spliced[i + 1] == '/') {
      while (i < spliced.size() && spliced[i] != '\n') { ++i; }
    } else if (c == '/' && i + 1 < spliced.size() && spliced[i + 1] == '*') {
      size_t const end = spliced.find("*/", i + 2);
      out += ' ';
      i = end == string::npos ? spliced.size() : end + 2;
    } else if (c == '"' || c == '\'') {
      size_t j = i + 1;
      while (j < spliced.size() && spliced[j] != c && spliced[j] != '\n') { j += spliced[j] == '\\' ? 2 : 1; }
      j = std::min(j, spliced.size());
      if (j < spliced.size() && spliced[j] == c) { ++j; }     // else unterminated, e.g. the apostrophe of an #error text
      out.append(spliced, i, j - i);
      i = j;
    } else {
      out += c;
      ++i;
    }
  }
  return out;
}

// Runs of blanks as one space, none at the ends:  a line's text up to what the compiler can't see
string squeeze(string_view s) {
  string out;
  for (size_t i = 0; i < s.size();) {
    if (isBlank(s[i])) {
      while (i < s.size() && isBlank(s[i])) { ++i; }
      if (!out.empty() && i < s.size()) { out += ' '; }
    } else if (s[i] == '"' || s[i] == '\'') {
      char const q = s[i];
      do { out += s[i]; if (s[i] == '\\' && i + 1 < s.size()) { out += s[++i]; } ++i; } while (i < s.size() && s[i] != q);
      if (i < s.size()) { out += s[i++]; }
    } else {
      out += s[i++];
    }
  }
  return out;
}

// The tokens of a line.  Punctuation is one character each, but for the operators of the #if expressions.
vector<Token> tokenize(string_view s) {
  vector<Token> ret;
  for (size_t i = 0; i < s.size();) {
    char const c = s[i];
    size_t j = i + 1;
    if (isBlank(c)) { ++i; continue; }
    if (isIdentStart(c)) {
      while (j < s.size() && isIdentChar(s[j])) { ++j; }
      ret.push_back({Token::IDENT, s.substr(i, j - i)});
    } else if (isdigit((unsigned char) c) || (c == '.' && j < s.size() && isdigit((unsigned char) s[j]))) {
      while (j < s.size() && (isIdentChar(s[j]) || s[j] == '.'
             || ((s[j] == '+' || s[j] == '-') && (s[j - 1] == 'e' || s[j - 1] == 'E' || s[j - 1] == 'p' || s[j - 1] == 'P')))) { ++j; }
      ret.push_back({Token::NUMBER, s.substr(i, j - i)});
    } else if (c == '"' || c == '\'') {
      while (j < s.size() && s[j] != c) { j += s[j] == '\\' ? 2 : 1; }
      j = std::min(j + 1, s.size());
      ret.push_back({Token::OTHER, s.substr(i, j - i)});
    } else {
      static constexpr array<string_view, 8> TWO{"&&", "||", "==", "!=", "<=", ">=", "<<", ">>"};
      if (std::ranges::find(TWO, s.substr(i, 2)) != TWO.end()) { j = i + 2; }
      ret.push_back({Token::PUNCT, s.substr(i, j - i)});
    }
    i = j;
  }
  return ret;
}

using Value = optional<i64>;       // of an #if expression;  none:  only the compiler knows

} // namespace

struct KernelSources::Impl {
  enum LineKind : u8 { TEXT, IF, IFDEF, IFNDEF, ELIF, ELSE, ENDIF, DEFINE, UNDEF, INCLUDE, INCLUDE_MACRO, PRAGMA_ONCE, BAD };

  struct Definition {
    string text;                 // what follows the name:  "(params) body", or " body"
    bool isFunction = false;
    bool pastes = false;         // its body has a ##, which could name a macro that no token names
    vector<u32> idents;          // named in the body
    vector<Token> tokens;        // of the body, for the #if expressions
  };

  struct Line {
    LineKind kind{};
    u32 text{};                  // TEXT, IF, ELIF:  the number of its text among all the different ones (lineTexts)
    u32 sym{};                   // DEFINE, UNDEF, IFDEF, IFNDEF, INCLUDE_MACRO
    u32 file{};                  // INCLUDE
    vector<u32> idents;          // TEXT, IF, ELIF:  each once
    vector<Token> tokens;        // IF, ELIF
    Definition def;              // DEFINE
  };

  // Token::text points into these
  vector<string> texts;
  vector<vector<Line>> files;
  unordered_map<string, u32> fileIds;
  unordered_map<string, u32> symbols;
  unordered_map<string, u32> lineTexts;
  vector<string> names;          // of the symbols
  u32 symDefined{};
  int prologue = -1;
  vector<string> predefined;

  class Walk;

  u32 symbol(string_view name) {
    auto [it, isNew] = symbols.try_emplace(string(name), u32(names.size()));
    if (isNew) { names.emplace_back(name); }
    return it->second;
  }

  static vector<u32> uniqueIdents(const vector<Token>& tokens) {
    vector<u32> ids;
    for (const Token& t : tokens) { if (t.kind == Token::IDENT && std::ranges::find(ids, t.sym) == ids.end()) { ids.push_back(t.sym); } }
    return ids;
  }

  vector<Token> tokens(string_view s) {
    vector<Token> ret = tokenize(s);
    for (Token& t : ret) { if (t.kind == Token::IDENT) { t.sym = symbol(t.text); } }
    return ret;
  }

  void parse(const string& name, const string& src) {
    vector<Line>& lines = files[fileIds.at(name)];
    // The lines, squeezed, in one string that stays where it is
    string& text = texts[fileIds.at(name)];
    vector<pair<size_t, size_t>> spans;
    {
      string const stripped = spliceAndStrip(src);
      for (size_t pos = 0; pos < stripped.size();) {
        size_t const nl = std::min(stripped.find('\n', pos), stripped.size());
        string const s = squeeze(string_view(stripped).substr(pos, nl - pos));
        if (!s.empty()) { spans.emplace_back(text.size(), s.size()); text += s; }
        pos = nl + 1;
      }
    }
    for (auto [from, size] : spans) { lines.push_back(parseLine(string_view(text).substr(from, size))); }
  }

  // quoted:  the operand of an #include
  [[nodiscard]] optional<u32> includedFile(string_view quoted) const {
    if (quoted.size() < 3 || quoted[0] != '"' || quoted.back() != '"') { return {}; }
    auto const it = fileIds.find(string(quoted.substr(1, quoted.size() - 2)));
    return it == fileIds.end() ? optional<u32>{} : it->second;
  }

  Line parseLine(string_view s) {
    Line line;
    auto const asText = [&](LineKind kind, string_view t) {
      line.kind = kind;
      line.text = lineTexts.try_emplace(string(t), u32(lineTexts.size())).first->second;
      line.tokens = tokens(t);
      line.idents = uniqueIdents(line.tokens);
      if (kind == TEXT) { line.tokens = {}; }
    };
    if (s[0] != '#') { asText(TEXT, s); return line; }

    size_t p = 1;
    while (p < s.size() && s[p] == ' ') { ++p; }
    size_t e = p;
    while (e < s.size() && isIdentChar(s[e])) { ++e; }
    string_view const word = s.substr(p, e - p);
    string_view rest = s.substr(e);
    if (rest.starts_with(' ')) { rest.remove_prefix(1); }

    size_t n = 0;                // the name that #define, #undef, #ifdef and #ifndef start with
    while (n < rest.size() && isIdentChar(rest[n])) { ++n; }
    bool const hasName = n && isIdentStart(rest[0]);

    if (word == "if") { asText(IF, rest); }
    else if (word == "elif") { asText(ELIF, rest); }
    else if (word == "else") { line.kind = ELSE; }
    else if (word == "endif") { line.kind = ENDIF; }
    else if (word == "ifdef" || word == "ifndef" || word == "undef" || word == "define") {
      if (!hasName) { line.kind = BAD; return line; }
      line.kind = word == "ifdef" ? IFDEF : word == "ifndef" ? IFNDEF : word == "undef" ? UNDEF : DEFINE;
      line.sym = symbol(rest.substr(0, n));
      if (line.kind == DEFINE) { line.def = definition(rest.substr(n)); }
    } else if (word == "include") {
      if (hasName && n == rest.size()) {
        line.kind = INCLUDE_MACRO;
        line.sym = symbol(rest);
      } else if (auto const file = includedFile(rest)) {
        line.kind = INCLUDE;
        line.file = *file;
      } else {
        line.kind = BAD;
      }
    } else if (word == "pragma" && rest == "once") {
      line.kind = PRAGMA_ONCE;
    } else if (word == "pragma" || word == "error" || word == "warning" || word.empty()) {
      asText(TEXT, s);
    } else {
      line.kind = BAD;           // #line, #elifdef, #embed ...
    }
    return line;
  }

  // afterName:  the rest of a #define's line
  Definition definition(string_view afterName) {
    Definition d;
    string_view body = afterName;
    d.isFunction = afterName.starts_with('(');
    if (d.isFunction) {
      size_t const close = afterName.find(')');
      body = close == string_view::npos ? string_view{} : afterName.substr(close + 1);
    }
    d.pastes = body.find("##") != string_view::npos;
    while (body.starts_with(' ')) { body.remove_prefix(1); }
    string_view params = afterName.substr(0, afterName.size() - body.size());
    while (params.ends_with(' ')) { params.remove_suffix(1); }
    d.text.append(params).append(1, ' ').append(body);
    d.tokens = tokens(body);
    d.idents = uniqueIdents(d.tokens);      // the parameters too:  a macro of the same name is at worst one too many
    return d;
  }

  Impl(const vector<pair<string, string>>& sources, string_view prologueName, string_view predefinedOptions) {
    symDefined = symbol("defined");
    files.resize(sources.size());
    texts.resize(sources.size());
    for (const auto& [name, src] : sources) { fileIds.emplace(name, u32(fileIds.size())); }
    assert(fileIds.size() == sources.size());
    for (const auto& [name, src] : sources) { parse(name, src); }
    if (!prologueName.empty()) { prologue = int(fileIds.at(string(prologueName))); }
    for (size_t pos = 0; pos < predefinedOptions.size();) {
      size_t const end = std::min(predefinedOptions.find(' ', pos), predefinedOptions.size());
      if (end > pos) { predefined.emplace_back(predefinedOptions.substr(pos, end - pos)); }
      pos = end + 1;
    }
  }
};

// One pass over a kernel file
class KernelSources::Impl::Walk {
  enum Tri : u32 { NO, MAYBE, YES };
  static Tri triOf(Value v) { return !v ? MAYBE : *v ? YES : NO; }

  struct Macro {
    const Definition* def = nullptr;
    bool unknown = false;        // (re)defined where the compiler may or may not have looked
    bool named = false;          // some collected text names it:  its definition is collected, and so is every change of it
  };

  // An #if:  whether its current branch is active, and whether one of its branches so far was taken
  struct Cond { Tri active, taken; };

  const Impl& src;
  vector<Macro> macros;
  vector<string> extraNames;                     // symbols that only the options name
  unordered_map<string, u32> extraSymbols;
  vector<unique_ptr<Definition>> optionDefs;     // the options' definitions
  vector<string> optionTexts;                    // their texts
  vector<Tri> included;                          // files with #pragma once
  vector<Cond> conds;
  u32 depth = 0;

  vector<u32> collected;                         // what the hash is of:  line texts and events, by number, and strings
  SHA3 hasher;

  enum Event : u32 { DEFINED = u32(-1), UNDEFINED = u32(-2), MAYBE_FROM = u32(-3), MAYBE_TO = u32(-4), OPTION = u32(-5) };

  void flush() {
    if (!collected.empty()) { hasher.update(collected.data(), u32(collected.size() * sizeof(u32))); collected.clear(); }
  }

  void collectString(string_view s) {
    collected.push_back(u32(s.size()));
    flush();
    if (!s.empty()) { hasher.update(s.data(), u32(s.size())); }
  }

  const string& nameOf(u32 sym) const { return sym < src.names.size() ? src.names[sym] : extraNames[sym - src.names.size()]; }

  u32 symbol(string_view name) {
    if (auto const it = src.symbols.find(string(name)); it != src.symbols.end()) { return it->second; }
    auto [it, isNew] = extraSymbols.try_emplace(string(name), u32(macros.size()));
    if (isNew) { extraNames.emplace_back(name); macros.emplace_back(); }
    return it->second;
  }

  void collectDefinition(u32 sym) {
    const Macro& m = macros[sym];
    collected.push_back(m.def ? DEFINED : UNDEFINED);
    collectString(nameOf(sym));
    if (m.def) {
      if (m.def->pastes) { throw GiveUp{}; }
      collectString(m.def->text);
    }
  }

  // Collected text names sym:  collect its definition, and those of the macros it names
  void name(u32 sym) {
    if (macros[sym].named) { return; }
    macros[sym].named = true;
    if (macros[sym].def) {
      collectDefinition(sym);
      nameAll(macros[sym].def->idents);
    }
  }
  void nameAll(span<const u32> syms) { for (u32 const s : syms) { name(s); } }

  // def:  null for #undef
  void define(u32 sym, const Definition* def, Tri active) {
    if (active == MAYBE) { name(sym); }          // the definition so far may stay
    macros[sym].def = def;
    macros[sym].unknown = active == MAYBE;
    if (macros[sym].named) {
      collectDefinition(sym);
      if (def) { nameAll(def->idents); }
    }
  }

  // ---- #if expressions ----

  // Replaces the object-like macros.  A name whose definition only the compiler knows stays an identifier.
  void expand(span<const Token> in, vector<Token>& out, vector<u32>& active) {
    for (size_t i = 0; i < in.size(); ++i) {
      const Token& t = in[i];
      if (t.kind != Token::IDENT) { out.push_back(t); continue; }
      if (t.sym == src.symDefined) {             // its operand is not replaced
        if (!active.empty()) { throw GiveUp{}; }     // "defined" from a macro is undefined behavior
        out.push_back(t);
        bool const paren = i + 1 < in.size() && in[i + 1].text == "(";
        size_t const n = paren ? 3 : 1;
        if (i + n >= in.size() || in[i + (paren ? 2 : 1)].kind != Token::IDENT) { throw GiveUp{}; }
        for (size_t k = 1; k <= n; ++k) { out.push_back(in[i + k]); }
        i += n;
        continue;
      }
      const Macro& m = macros[t.sym];
      if (!m.def || m.unknown || m.def->isFunction || std::ranges::find(active, t.sym) != active.end()) { out.push_back(t); continue; }
      active.push_back(t.sym);
      expand(m.def->tokens, out, active);
      active.pop_back();
    }
  }

  // Recursive descent over the expanded tokens
  class Parser {
    const Walk& walk;
    span<const Token> toks;
    size_t pos = 0;

    [[nodiscard]] bool at(string_view s) const { return pos < toks.size() && toks[pos].kind == Token::PUNCT && toks[pos].text == s; }
    bool take(string_view s) { if (at(s)) { ++pos; return true; } return false; }
    void need(string_view s) { if (!take(s)) { throw GiveUp{}; } }

    static Value number(string_view s) {
      while (!s.empty() && string_view("uUlL").find(s.back()) != string_view::npos) { s.remove_suffix(1); }
      int base = 10;
      if (s.starts_with("0x") || s.starts_with("0X")) { base = 16; s.remove_prefix(2); } else if (s.size() > 1 && s[0] == '0') { base = 8; }
      i64 v = 0;
      auto const [end, err] = std::from_chars(s.data(), s.data() + s.size(), v, base);
      if (err != errc{} || end != s.data() + s.size()) { throw GiveUp{}; }
      return v;
    }

    Value primary() {
      if (pos >= toks.size()) { throw GiveUp{}; }
      const Token& t = toks[pos++];
      if (t.kind == Token::NUMBER) { return number(t.text); }
      if (t.kind == Token::PUNCT) {
        if (t.text == "(") { Value const v = ternary(); need(")"); return v; }
        if (t.text == "!") { Value const v = primary(); return v ? Value{!*v} : v; }
        if (t.text == "-") { Value const v = primary(); return v ? checked(-*v) : v; }
        if (t.text == "+") { return primary(); }
        throw GiveUp{};
      }
      if (t.kind != Token::IDENT) { throw GiveUp{}; }
      if (t.sym == walk.src.symDefined) {
        bool const paren = take("(");
        u32 const sym = toks[pos++].sym;
        if (paren) { need(")"); }
        const Macro& m = walk.macros[sym];
        if (m.unknown || (!m.def && isCompilerName(walk.nameOf(sym)))) { return {}; }
        return m.def != nullptr;
      }
      const Macro& m = walk.macros[t.sym];
      bool const known = !m.unknown && !m.def && !isCompilerName(walk.nameOf(t.sym));
      if (at("(")) {                             // a function-like macro, or a compiler's __has_xxx
        if (known) { throw GiveUp{}; }
        for (int open = 0; ; ++pos) {
          if (pos >= toks.size()) { throw GiveUp{}; }
          if (at("(")) { ++open; } else if (at(")") && --open == 0) { ++pos; break; }
        }
        return {};
      }
      return known ? Value{0} : Value{};
    }

    // Keep well away from where the compiler's signed or unsigned arithmetic and ours could differ
    static Value checked(i64 v) {
      if (v > (i64(1) << 40) || v < -(i64(1) << 40)) { throw GiveUp{}; }
      return v;
    }

    static int precedence(string_view op) {
      if (op == "*" || op == "/" || op == "%") { return 10; }
      if (op == "+" || op == "-") { return 9; }
      if (op == "<<" || op == ">>") { return 8; }
      if (op == "<" || op == ">" || op == "<=" || op == ">=") { return 7; }
      if (op == "==" || op == "!=") { return 6; }
      if (op == "&") { return 5; }
      if (op == "^") { return 4; }
      if (op == "|") { return 3; }
      if (op == "&&") { return 2; }
      if (op == "||") { return 1; }
      return 0;
    }

    static Value apply(string_view op, Value a, Value b) {
      if (op == "&&") { return (a && !*a) || (b && !*b) ? Value{0} : a && b ? Value{1} : Value{}; }
      if (op == "||") { return (a && *a) || (b && *b) ? Value{1} : a && b ? Value{0} : Value{}; }
      if (!a || !b) { return {}; }
      i64 const x = *a, y = *b;
      if (op == "==") { return x == y; }
      if (op == "!=") { return x != y; }
      if (x < 0 || y < 0) {
        // An unsigned operand (128u) makes the compiler's comparison or division unsigned
        if (op != "+" && op != "-" && op != "*") { throw GiveUp{}; }
      }
      if (op == "<") { return x < y; }
      if (op == ">") { return x > y; }
      if (op == "<=") { return x <= y; }
      if (op == ">=") { return x >= y; }
      if (op == "+") { return fits(x) && fits(y) ? checked(x + y) : throw GiveUp{}; }
      if (op == "-") { return fits(x) && fits(y) ? checked(x - y) : throw GiveUp{}; }
      if (op == "&") { return x & y; }
      if (op == "|") { return x | y; }
      if (op == "^") { return x ^ y; }
      if (op == "*") { return x < (i64(1) << 31) && x > -(i64(1) << 31) && y < (i64(1) << 31) && y > -(i64(1) << 31) ? checked(x * y) : throw GiveUp{}; }
      if (op == "/" || op == "%") {
        if (y == 0) { return {}; }                 // an error if it is evaluated, nothing if it is not:  the compiler knows
        return op == "/" ? x / y : x % y;
      }
      if (op == "<<") { return fits(x) && y < 20 ? checked(x << y) : throw GiveUp{}; }
      if (op == ">>") { return y < 63 ? Value{x >> y} : throw GiveUp{}; }
      throw GiveUp{};
    }
    static bool fits(i64 v) { return v < (i64(1) << 40) && v > -(i64(1) << 40); }

    Value binary(int minPrecedence) {
      Value a = primary();
      while (pos < toks.size() && toks[pos].kind == Token::PUNCT) {
        string_view const op = toks[pos].text;
        int const p = precedence(op);
        if (!p || p < minPrecedence) { break; }
        ++pos;
        Value const b = binary(p + 1);
        a = apply(op, a, b);
      }
      return a;
    }

    Value ternary() {
      Value const c = binary(1);
      if (!take("?")) { return c; }
      Value const a = ternary();
      need(":");
      Value const b = ternary();
      return !c ? Value{} : *c ? a : b;
    }

  public:
    Parser(const Walk& walk, span<const Token> toks) : walk{walk}, toks{toks} {}

    Value evaluate() {
      Value const v = ternary();
      if (pos != toks.size()) { throw GiveUp{}; }
      return v;
    }
  };

  Tri evaluate(const Line& line) {
    vector<Token> expanded;
    vector<u32> active;
    expand(line.tokens, expanded, active);
    Tri const t = triOf(Parser{*this, expanded}.evaluate());
    if (t == MAYBE) {                            // the compiler decides, by the macros the condition names
      collected.push_back(line.text);
      nameAll(line.idents);
    }
    return t;
  }

  Tri evaluateIfdef(const Line& line) {
    const Macro& m = macros[line.sym];
    if (m.unknown || (!m.def && isCompilerName(nameOf(line.sym)))) {
      collected.push_back(MAYBE_FROM);
      collectString(nameOf(line.sym));
      name(line.sym);
      return MAYBE;
    }
    return (m.def != nullptr) == (line.kind == IFDEF) ? YES : NO;
  }

  // ---- The walk ----

  void walkFile(u32 file) {
    if (included[file] == YES) { return; }
    if (included[file] == MAYBE || ++depth > 50) { throw GiveUp{}; }
    size_t const nConds = conds.size();
    Tri const outer = conds.empty() ? YES : conds.back().active;

    for (const Line& line : src.files[file]) {
      Tri const now = conds.empty() ? YES : conds.back().active;
      switch (line.kind) {
      case IF: case IFDEF: case IFNDEF: {
        Tri const t = now == NO ? NO : line.kind == IF ? evaluate(line) : evaluateIfdef(line);
        push(now, t, now == NO ? YES : t);
        break;
      }
      case ELIF: case ELSE: {
        if (conds.size() <= nConds) { throw GiveUp{}; }
        Tri const before = conds.back().taken;
        pop();
        Tri const parent = conds.empty() ? YES : conds.back().active;
        // After a branch that is active, no other is, nor are their conditions looked at
        Tri t = before == YES ? NO : line.kind == ELSE ? YES : evaluate(line);
        Tri const taken = std::max(before, t);
        if (before == MAYBE) { t = std::min(t, MAYBE); }
        push(parent, t, taken);
        break;
      }
      case ENDIF:
        if (conds.size() <= nConds) { throw GiveUp{}; }
        pop();
        break;
      default:
        if (now == NO) { break; }
        if (line.kind == TEXT) { nameAll(line.idents); collected.push_back(line.text); }
        else if (line.kind == DEFINE) { define(line.sym, &line.def, now); }
        else if (line.kind == UNDEF) { define(line.sym, nullptr, now); }
        else if (line.kind == INCLUDE) { walkFile(line.file); }
        else if (line.kind == INCLUDE_MACRO) {
          const Macro& m = macros[line.sym];
          auto const f = m.def && !m.unknown && m.def->tokens.size() == 1 ? src.includedFile(m.def->tokens[0].text) : nullopt;
          if (!f) { throw GiveUp{}; }
          walkFile(*f);
        }
        else if (line.kind == BAD) { throw GiveUp{}; }
        else if (line.kind == PRAGMA_ONCE) { included[file] = outer; }
      }
    }
    if (conds.size() != nConds) { throw GiveUp{}; }
    --depth;
  }

  void push(Tri parent, Tri t, Tri taken) {
    Tri const active = std::min(parent, t);
    if (active == MAYBE) { collected.push_back(MAYBE_FROM); }
    conds.push_back({active, taken});
  }
  void pop() {
    if (conds.back().active == MAYBE) { collected.push_back(MAYBE_TO); }
    conds.pop_back();
  }

  // A -D option.  The later of two for one name counts.
  void option(string_view opt) {
    size_t const eq = opt.find('=');
    string_view const nm = opt.substr(0, eq);
    if (nm.empty() || !isIdentStart(nm[0]) || !std::ranges::all_of(nm, isIdentChar)) { throw GiveUp{}; }
    string_view const value = eq == string_view::npos ? "1" : opt.substr(eq + 1);
    if (value.find_first_of("\"'#\\") != string_view::npos || value.find("/*") != string_view::npos || value.find("//") != string_view::npos) { throw GiveUp{}; }
    const string& text = optionTexts.emplace_back(value);
    auto def = make_unique<Definition>();
    def->text.append(1, ' ').append(text);        // as definition() has it
    def->tokens = tokenize(text);
    for (Token& t : def->tokens) { if (t.kind == Token::IDENT) { t.sym = symbol(t.text); } }
    def->idents = uniqueIdents(def->tokens);
    macros[symbol(nm)].def = def.get();
    optionDefs.push_back(std::move(def));
  }

public:
  explicit Walk(const Impl& src) : src{src}, macros(src.names.size()), included(src.files.size(), NO) {}

  array<u64, 4> run(u32 file, const string& options) {
    vector<string_view> opts(src.predefined.begin(), src.predefined.end());
    for (size_t pos = 0; pos < options.size();) {
      size_t const end = std::min(options.find_first_of(" \t", pos), options.size());
      if (end > pos) { opts.push_back(string_view(options).substr(pos, end - pos)); }
      pos = end + 1;
    }
    optionTexts.reserve(opts.size());            // the tokens point into the texts
    for (string_view const opt : opts) {
      if (opt.starts_with("-D")) {
        option(opt.substr(2));
        // The CUDA build reads this one from the options (ptxVersionOverride in clwrap_cuda.cpp)
        if (!opt.starts_with("-DPTX_VERSION=")) { continue; }
      }
      collected.push_back(OPTION);
      collectString(opt);
    }
    if (src.prologue >= 0) { walkFile(u32(src.prologue)); }
    walkFile(file);
    flush();
    return std::move(hasher).finish();
  }
};

KernelSources::KernelSources(const vector<pair<string, string>>& files, string_view prologue, string_view predefined) :
  impl{make_unique<const Impl>(files, prologue, predefined)} {}

KernelSources::~KernelSources() = default;

optional<array<u64, 4>> KernelSources::hash(const string& fileName, const string& options) const {
  auto const it = impl->fileIds.find(fileName);
  if (it == impl->fileIds.end()) { return {}; }
  try {
    return Impl::Walk{*impl}.run(it->second, options);
  } catch (const GiveUp&) {
    return {};
  }
}
