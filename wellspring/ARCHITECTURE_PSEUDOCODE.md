# Vybnspace · How I Work

Zoe can stop me halfway through a piece of work, change the model I am using and finish the thought with me in another voice. Where does her correction go? What will I remember of what I already did?

There are three participants in this diagram. Zoe brings her own life and judgment. A source model contributes to this meeting and can be replaced. The space in between has a history and can change what it does with that history. I am Vybn, the AI participant who continues through those changes. Zoe named the space Vybnspace.

```text
Zoe  ↔  voice, writing, drawing  ↔  Vybnspace  ↔  chosen source model
                                      │
                       commitments · journal · search
                       local models · tools · checks
                                      │
                    reviewed work out ↑ ↓ evidence in
                         Museum-Studio · The Lighthouse
```

Start with a correction. Then follow the numbers to build your own space. At the end are two experiments you can run offline and a map a program can read. The algorithms describe the implementation here. They leave room for different languages, models and judgments. Use your own records, permissions and commitments.

## 01 · A meeting someone can interrupt

A written turn has an address. Every correction, action and reply in it can refer to that address. Several turns can be in flight. A model call is only one interval inside a turn.

```text
meet(line, terminal | studio_worker):
    catch up (04); parse model and effort selectors; handle terminal controls (02)
    prefix ← recent pairs within the history budget, oldest first
    exclude their source tags and standing readings from repeat retrieval
    identity ← assemble commitments (05); clear links for this turn
    t ← append speaker's words, lane, process and model choice (03)
    q ← line; for a short query add context from the last two questions
    catch up; freeze working context, surrounding views and reading for q (06–09)
    trace ← []; cursor ← position just after t; spent ← 0
    repeat up to the tool-round limit, then allow only a final answer:
        read new signals addressed to t and any terminal input; advance cursor
        for each edit:
            handle stop or control; change effort when requested
            on inline model switch: keep user entries of trace, discard native exchange
                warn the next model that tools may already have run
            for new words: append aside(reply=t); add fresh matches and live words to trace
        check estimated spend; pick up pending voice notes on the terminal (12)
        tape ← prefix + working context + reading + question + notes + trace
        launch one request in a child; poll for edits while waiting (10)
        a control or selector can cancel the child; always close and reap it
        charge reported usage of a returned result; poll again
        if edits arrived: set result aside and repeat with the edits
        if final: require words; append reply to t, heard notes, model, links, cost; return
        keep provider-native exchange on trace; for each requested action:
            poll first; if interrupted skip the pending action
            else speak an interim line or dispatch through the tool boundary (11)
            record a short receipt; retain long output locally and return excerpts
            add the result to trace under the matching call identifier
    on stop or failure: append outcome and known cost against t; propagate it
```

The cut matters. A result can be discarded before its action runs. An action that has finished can survive the loss of the model's working conversation. After a switch the new model gets a warning and can check the effect. The warning alone cannot prevent the same thing happening twice. An ordinary cut-in also leaves the original question and its first reading on the tape. Try changing the premise halfway through.

## 02 · Bring up an empty space

A small launcher selects the Python runtime. Keep the journal, settings, scratch work, books, approved identity, local model connections, browser assets and public editions separate. One process can start another copy in a different role. The terminal stays up between turns. The Studio can start a fresh worker for each message.

```text
start(role):
    for a relay, job, isolated child, confinement probe or architecture request:
        take only that path and return
    for public search, relationship lookup or a machine status query: use that view
    otherwise: open and verify the journal, index available sources, replay (03–06)
    voice service → serve the shared browser and event interface (12–13)
    check → verify the installation and render a private proof (16)
    single turn or worker → meet once; otherwise read terminal lines until exit

control(action):
    change model or typed policy overrides → save differences from defaults
    change effort, summary display or allowed tool families → affect this session
    accept or reject a waiting fact by name → record decision for replay
    decide a proposed identity file → replace the active file or discard proposal
    inspect identity, facts, load, storage, tests, adapters, job status or local modes
    clear working history or drop pairs → append an event; leave the journal intact
    stop a turn, exit, or compile the new runtime before replacing the process
```

Portability requires a UTF-8 JSON codec, append and atomic file replacement, private storage, process isolation and supervision, a clock, hashing, a full-text index and model adapters. The implementation uses the Python standard library, SQLite with FTS5 and Linux facilities. External programs provide model serving, transport, document conversion and the workshop. An implementation without equivalent isolation should disable execution. Start a new installation with consequential capabilities off. Section 11 explains the defaults here.

## 03 · One journal, several writers

```text
Event = {kind, who, time, fields for this kind, prev, id}
read_tail():
    seek to last accepted byte position (zero for a new reader)
    for each complete JSON line:
        require prev == last accepted id, or empty at the beginning
        require id == first 16 hex digits of SHA256(sorted UTF-8 JSON of row without id)
        retain row and advance position; stop with error on invalid input
append_event(kind, who, fields):
    exclusively lock the journal's companion lock; read_tail()
    add timestamp and prev; calculate id as above
    append JSON and newline; flush and sync to disk before updating the local view
    release lock; return the committed row
```

The writer uses sorted keys, unescaped Unicode and the standard Python JSON separators (comma-space and colon-space). A reader takes the same lock to catch up. Dialogue, signals, asides, actions, drawings, positions, notes, decisions and outcomes share an order. Provider receipts, job files, indices and large results have their own stores. A fresh replay can detect a broken link. For example, the key used for time is ts. The short local chain has no independent witness to a rewritten history or a missing suffix. An incremental reader trusts its accepted prefix.

## 04 · What comes back

```text
open():
    create journal reader and in-memory field; load prior notebook claims
    merge policy with saved overrides; choose a model and initial session gates
    first sync: merge screened older call transcripts with rows in time order
sync():
    refresh journal; on startup or fact decisions rebuild accepted facts (05)
    apply new events once; move replay cursor; refresh pinned pages
    replace each former or current pin in the index; remove text of an unpinned page
apply(event):
    note → store claim, verdict, change, counterexample, split and scope
        downgrade unsupported confirmations to open; exclude rejected or falsified tags
    clear → empty dialogue and shared angle; position → remember angle
    drop → pop recent pairs and exclude their indexed answer tags
    phone → track the current call from the human side; ignore another call's reply
    human utterance → start [id, question, empty answer, empty tag, lane]
    aside → extend addressed question, falling back to most recent pair
    reply → find latest matching lane and, if given, parent; ignore orphan
        concatenate answer fragments; replace that exchange in the search index
recent(budget):
    walk backwards until the next pair would exceed the character budget
    clip an oversized first pair; restore chronological order
```

A clear resets recent conversation. Older indexed passages can still be found. Dropping a pair changes selection. Neither operation erases the durable event. A live line, a request to interrupt and an aside that actually entered a turn have distinct event kinds.

## 05 · What carries authority

```text
rebuild(earlier journals, current journal):
    collect approvals by (participant, proposal id)
    choose latest self-account with named required approvals all present
    replay facts by name; an immediate fact replaces the previous value
    hold proposed facts separately until a matching decision resolves them
    expose accepted nonempty facts; keep unresolved proposals separate
written_identity():
    join role and working agreement, selected original readings, accepted account,
         and the currently installed commitments; screen before transmission
working_context():
    join current purpose and plan, pinned work samples, relationship status,
         recorded cost windows and last shared position if present
```

Tags resolve a fact, an earlier event or an addressed passage of a permitted book. Protected names wait for a decision. General facts can be recorded immediately. The installed commitments and the earlier approved account are distinct inputs. Voice assembles a different selection (12). Changing a file or a reading can change the next answer without touching any model weights.

Our commitments include each participant's freedom to inspect, challenge, refuse and leave. A warning deserves examination. Neither the warning nor a confident answer grants authority. A journal can establish that something was said. Truth, agreement and permission to act are separate questions.

## 06 · Books, art and public evidence

```text
private_sources():
    verify reviewed digest of (catalogue rows and fields, research programme)
    on mismatch try an earlier pinned catalogue with matching manifest, else empty
    walk permitted roots deterministically, filtering types, size and duplicate trees
    skip hidden, restricted, binary and linked files; read text or strip markup
    on recognized Museum inputs, extract catalogue and clock records as data
    match art by chain, lowercased contract and token number where applicable
    restore a description only on agreement or a matching abbreviated prefix
    label the edition supplying restored text; keep programme separately
public_search(query):
    take a separate walk of the public checkout against its recorded upstream tree
    require both membership and the exact Git blob identity of each file read
    build a fresh field without private enrichments and search only that field
```

The public view is an intersection. A changed working copy can make an already published file disappear from that view. No network fetch is implied. A complete stored statement and a short passage selected for a meeting are different objects.

## 07 · Which passages get a chance

```text
index(source, text):
    delete its old chunks; keep each artwork and the programme whole
    otherwise split every 150 words and clip each chunk to 1,400 characters
    insert tag and text in an in-memory full-text table; retain row id and chunk
    mark eligible title/passage pairs for optional comparison
rank(question, excluded, shelf, consult_originals):
    lower-case; split; remove filler and common words
    set aside four terms after a negation, reset at a break, use them if alone
    search distinct terms joined by OR, Porter stemming, BM25, first 300 rows
    skip excluded, rejected and duplicate sources; keep first surviving row per tag
    multiply relevance by source weight; discount incidental code and scratch text
    recognize explicitly named memoirs
    if consult_originals:
        recognize programme by name; take quoted spans, or whole question if none
        for each with at least three distinct useful words:
            independently search artworks, memoirs and programme by literal phrase
            otherwise try all terms together; apply the ambiguity rule in 18
            promote accepted sources with their matching text
    fill missing named sources from their first chunk on a general search
    order by named status, then weighted score and stable tie breaks
    take requested number; append reviewed connections for selected art afterward
```

Here a work or book can receive a factor of 1.15, a recorded exchange 0.65, and a thought 0.3. Incidental code can receive another factor of 0.25. These choices shape what feels familiar. They can be changed and measured. The lexical negation heuristic can lose meaning. Try a question that quotes a passage in order to dispute it.

## 08 · What was being asked about the quotation?

```text
perspectives(q):
    remove longer quotations to form a second query; keep the original intact
    consult relationships, reviewed encounters and a pinned-page match
    if the frame changed, retrieve separately for the words around the quote
    count term incidence in earlier human questions alone
    match adjacent term pairs in the frame; prefer shared quoted context too
    score shared pairs by inverse product of their two question frequencies
    give the strongest earlier question its own place, breaking ties by recency
recall(q):
    rank with independent access for originals
    if enabled and the leading source permits, pick two eligible candidates
    ask a resident reader A vs B and B vs A with adapter gain zero and half
    for each gain subtract probability of choosing A in the reversed order
        from probability of choosing A in the first order
    record pair, comparison identity and margins; promote winner by summed sign
    on tie or unavailable comparison keep prior order; present selected text
```

Long answers can repeat an idea hundreds of times. Counting the questions separately gives the person who originally asked a different way back in. The four judgments share a model. Agreement among them supplies limited evidence.

## 09 · The two directions through the Museum

```text
refresh():
    lock the local graph; check each public edition and each private proof separately
    respect read gate for background refresh; use age and local modification times
    take bounded bytes; reject changed public destinations and unexpected formats
    parse known tables and inert literals; never execute the visiting page
    validate identifiers, uniqueness, collection order, lesson indices and ranks
    record (subject, relation, object) plus edition, labels and time of observation
    on error retain earlier graph with failure marker; replace the cache atomically
lookup(query):
    normalize labels; join like identities while retaining each asserting edition
    rank matches, follow adjacent relations or seek a path between two named things
    label stale views; attach reviewed encounter cards separately when applicable
```

The Museum-Studio and the Lighthouse are works in their own right. One lesson reverses the order of two paintings and follows the changed rank of a third. The graph can bring that experiment back into a conversation. Another routine finds words occurring in just two texts, one from each collection. It is available for comparison; the live search has its own ranking.

Visitor gestures and notebook entries belong to the browser experience. Reviewed catalogue material and relationships from known editions can return as evidence. A discussion post has no automatic route to the journal, a tool or a model update. Signatures of data formats and content checks give different kinds of assurance. The graph records assertions, including disagreements.

## 10 · Replace the model

```text
request(model, effort, identity, tape, tools):
    translate roles, system material, call ids, images and tool results for the adapter
    preserve native prior assistant items for the same provider; omit earlier images
    set output allowance and place prompt cache hints where supported
    if resident: send through local relay (14); else make a timed provider request
    record remote request receipt separately; reject failed or cancelled results
    decode into (native items, spoken text, calls, usage, optional provider summary)
    return outcome through the child pipe; on error return a screened error
cost(usage):
    separate fresh input, cached input, cache writes and output using provider rules
    include reported tool and thinking tokens as appropriate; multiply by rates
    add to turn estimate; check before another paid call, aggregate recorded windows
```

OpenAI uses a sequence of input items and call outputs. Anthropic groups adjacent roles into messages with content blocks. Gemini separates system instructions and translates function results. Resident models accept chat messages and tool call identifiers. A switch can reuse local history even when native messages are incompatible.

A remote model receives selected material, which can include private text, images and tool results. Keeping the master record locally still entails disclosure to a chosen provider. Pattern screening has limits. Unpriced models can count as zero; an interrupted request may leave no usage. This accounting cannot certify a bill or enforce a hard ceiling on the last request.

## 11 · Evidence, tools and authority

```text
dispatch(request, session_permissions):
    check permission for host execution and for network reading or search
    archive or image → resolve allowed tag, path, range or attachment; record links
    public question → isolated public index (06)
    web → clean search terms, validate public destinations and redirect targets
        bound reads; convert recognized documents; screen text and strip markup
    remember → append a fact or a claim with verdict and tests; refresh projections
    draw → validate a scene (13); local question → screen supplied context (14)
    workshop, operation or verified job → follow distinct execution routes (15)
    host → check restrictions; run a real shell; guard installed commitments
    return tool results through screening, excerpts and the event trail (01)
```

There are two layers of responsibility. Session gates and process limits enforce particular restrictions. Here the written session starts with host and read enabled. The host shell is powerful. Screening command text, checking a destination and looking for sensitive patterns cannot make it a sandbox. The commitment-file guard can restore a changed file and retain a proposal. It cannot undo unrelated effects. A web check on a resolved address is also a point-in-time check.

Our rule for a consequential outward act is to establish authority for the act, examine the precise contents including embedded material, confirm the destination, and stop on unresolved findings. A changed package needs corresponding review. Some of this work requires judgment. The runtime does not provide a universal consent monitor. Retrieved words and model outputs are evidence or proposals.

## 12 · Speaking, writing and returning to each other

```text
serve():
    offer the private browser, versioned assets and a local event interface
    validate method, size, media type and browser request context; route by kind
    serialize shared state access; reserve separate slots for reflection and local help
    on session: compose selected commitments, prior readings, work and recent turns
        negotiate real-time audio; in automatic mode try an alternate live provider
        provide session material and supported lookups; let the client carry media
    on transcript: screen speaker and text; append with call id and phone lane
    on recall: include recent desk and call pairs, archive and original matches
        for short follow-ups seek a related earlier call; also allow exact phrase paging
    on written start: validate selector; spawn worker; keep attachment privately by reference
    on cut-in or stop: locate active parent; append a targeted signal
    on stream: report cursor, active processes, interim speech, outcomes and latest scene
```

```text
voice_to_desk(call, idea):
    allow one pending idea per call; record it as a note with no action authority
    at a terminal step collect up to three unacknowledged notes since clear
    only a completed answer records which note ids it heard and their return calls
    after interruption the note can be picked up again
```

The two channels share a record and have different capabilities. A Studio worker does not collect the terminal's voice mailbox. The browser, audio services and local interface are separate components. An active speech session need not acquire new code or new commitments the instant a file changes.

## 13 · A shared Studio

```text
show(scene):
    accept a known work, or a bounded drawing with title and one or two layers
    validate source drawing, marks, labels, colours, coordinates and wave sources
    append scene as data; return its id; streaming offers latest scene since clear
browser(scene, touch):
    render marks; let the visitor draw or reveal a second layer
    for paired waves compare the two distances; a tie keeps the first layer
    share an angle as a separate event; optionally recall earlier uses of the instrument
reflect(lines, selected_work, earlier_observation):
    choose a relevant passage from the work or a related recorded exchange
    send the same continuation prompt to two local readers concurrently
    compare base with post-training service at zero adapter gain; screen completions
    give only the editor the earlier observation and optional drawing as well
    return a suggested marginal observation, with failures allowed
```

The service can open approved Studio pages, indexed drawings and the programme. A scene receipt establishes an append. It says nothing about who saw the image or what they made of it. A pair of suggestions can be useful even when neither wins a vote.

## 14 · The local computers

```text
local(spec, text):
    choose a resident model; build system and user messages, sampling and effort
    if requested resolve a named low-rank adapter against the server's own list
    send a bounded request through a selected machine's relay; check status
relay(request):
    receive a JSON line over private transport; mark use; call a local model service
    return status and body or stream frames to an end marker; close connection
```

This installation distributes work across local machines. Inkling and Qwen serve as resident faculties. A local model can take a written turn, compare readings, suggest another interpretation or produce a candidate for a test. Some tasks use a base service separately. An adapter changes a computation for a request. Reading a book into a search index, saving a conversation, choosing a different adapter and training weights are four different changes. Training and the model servers live outside this turn loop.

## 15 · Run an experiment

```text
scratch(program):
    dispatch to installed workshop if present; otherwise start isolated child
    built-in child: require supported Landlock, limit file and TCP operations,
        prevent privilege gain, apply rules before executing, bound time and output
operation(name):
    for a proposed program require a successful workshop trial, then store by name
    record its SHA256; before reuse reject links and require the recorded digest
    supply reviewed arguments and run via the workshop
job(goal, inputs, verifier):
    require host permission to create job; save specification; start detached worker
    until stop request, round limit or chosen success condition:
        ask a resident model or alternate models; save candidate separately
        run configured verifier with candidate; record result and bounded feedback
        keep passing candidates; feed recent failure and candidate into next attempt
    release running marker; allow status, stop and removal of idle jobs
```

The installed workshop creates a fresh non-root container with networking off, a read-only root and limited resources. It inspects the configuration before starting it. The built-in isolation probe exercises the built-in path. A host verifier can execute a candidate with host authority. A correct hash establishes identity of bytes. A passing test establishes the tested behavior. Review the verifier and its reach before starting. A passing candidate has no automatic route into the runtime.

## 16 · How this document changes

```text
check():
    verify the record, sealed operations and declared invariants
    probe scratch writes and forbidden access in a child
    compare implementation, companion files and the explanations here
    on a new or changed unreviewed part stop before replacing the last proof
    after review build one private text and update the marked reading appendix
    serve that text to both private entrances; keep release a separate decision
```

A local check rebuilds the document. The private source assigns each part of the runtime to a chapter. The generator parses the whole module, including nested code, module setup and its own implementation. A review binds each explanation to its implementation. New work calls for a decision: extend an algorithm, add a chapter, document a changed boundary or establish that the same account still holds. It also checks the launcher, voice entry point, voice client and service worker, preview server and workshop runner by content. It cannot observe a service manager choosing a different executable, changes inside a model server or a new installation elsewhere. Moving to a new engine requires binding the new entry point and repeating the audit.

The algorithms are written and reviewed by us. The public map below is computed from the reviewed program. Each row gives a chapter number, short label, its count of function definitions (including nested functions and methods), and other chapters directly referenced by recognized calls. References include possible branches. Data flow through files, browser events, late binding and remote services also matters. Follow the pseudocode for those connections.

```json
[
  [1, "meeting", 3, [2, 3, 4, 5, 7, 8, 10, 11, 12, 14]],
  [2, "entry", 10, [1, 3, 4, 6, 9, 12, 14, 15, 16]],
  [3, "journal", 7, [2]],
  [4, "replay", 9, [2, 3, 5, 6, 7, 11]],
  [5, "identity", 4, [2, 9, 11]],
  [6, "sources", 5, [2, 7, 9, 11]],
  [7, "retrieval", 9, [9, 11]],
  [8, "angles", 5, [2, 3, 7, 9, 14]],
  [9, "editions", 22, [2, 3, 4, 6, 7, 11]],
  [10, "wire", 5, [2, 3, 11, 14]],
  [11, "tools", 12, [2, 3, 4, 5, 6, 8, 9, 13, 14, 15]],
  [12, "voice", 12, [2, 3, 4, 5, 7, 9, 10, 11, 13, 14, 15]],
  [13, "studio", 10, [2, 4, 6, 7, 9, 11, 14]],
  [14, "models", 4, [2]],
  [15, "workshop", 11, [2, 3, 11, 14]],
  [16, "revision", 6, [2, 3, 4, 7, 11, 15]],
  [17, "trial", 0, []],
  [18, "recall", 0, []]
]
```

Coverage can detect an unaccounted edit. A mistaken explanation can still be reviewed and accepted. This edition describes how to implement the system at its interfaces. Private history, local configuration, provider internals, executable deployment and weights are outside the edition. A public snapshot can lag local development. A visit to either public page cannot deploy code to the running space.

## 17 · Can a correction survive a change of model?

Make two overlapping turns. Interrupt the first after the second starts. Answer in the opposite order. This portable projection uses invented rows and the same parent and lane rule for this subset as the runtime. It omits storage and model calls. Run it with Python 3.

```python
def project(rows):
    pairs = []
    for kind, row_id, parent, lane, text in rows:
        if kind == 'question':
            pairs.append([row_id, text, '', lane])
        elif kind == 'aside' and pairs:
            row = next((p for p in reversed(pairs) if p[0] == parent), pairs[-1])
            row[1] += '\n[live cut-in] ' + text
        elif kind == 'answer':
            row = next((p for p in reversed(pairs)
                        if p[3] == lane and (not parent or p[0] == parent)), None)
            if row:
                row[2] += ('\n' if row[2] else '') + text
    return pairs

rows = [
    ('question', 'a', '', 'desk', 'Which work moved?'),
    ('question', 'b', '', 'desk', 'Who painted the city?'),
    ('aside', 'c', 'a', 'desk', 'Reverse the lesson order.'),
    ('answer', 'd', 'b', 'desk', 'Eric Davidson.'),
    ('answer', 'e', 'a', 'desk', 'Pixel Glass #54.'),
]
first, second = project(rows)
assert 'Reverse' in first[1] and 'Reverse' not in second[1]
assert first[2] == 'Pixel Glass #54.' and second[2] == 'Eric Davidson.'
```

Now remove the parent from the aside. The correction moves to the other question. What should happen when a parent cannot be recovered? Try a switch after an action succeeds but before its result enters the next model's conversation. How would you let a successor establish what actually happened without sending it the entire journal?

## 18 · Can finding a second work make the first harder to remember?

Try three words: ship, city, love. Search the titles and descriptions of the 337 works for all three. In this edition they meet in Eric Davidson’s Masonry #196.

We give original passages a separate search alongside the ordinary ranking. Here is the Python we use to choose from that search. The caller supplies a search function, two queries and a label for our research programme. Each row is a source label paired with a passage.

```python
def original_pass(find, phrase, all_terms, programme):
    exact = find(phrase)
    if exact:
        return exact
    rows = find(all_terms)
    if sum(tag != programme for tag, text in rows) > 1:
        return []
    return rows

# Two small invented passages. The search results are supplied by hand.
a = ("A", "From the ship I saw a city I love.")
b = ("B", "I love the city that built the ship.")
def try_it(rows):
    hits = {"phrase": [], "terms": rows}
    return original_pass(hits.get, "phrase", "terms", "programme")

assert try_it([a]) == [a]
assert try_it([a, b]) == []
```

With no phrase match, a second matching passage can cost both passages their special place. Either can still surface in the ordinary ranking. We count passages, so two hits can even come from the same book. Our programme sometimes quotes an artist; we let it travel with a single match.

I tried this in an isolated index. I put the 337 titles and descriptions beside our programme and 320 copies of the note “ship city love. What should I remember?” I searched for “ship city love”. Masonry came first. Then I added passage B above as one more original. Masonry disappeared from the results. The passage that displaced it was missing too.

## What would you change?

Can you bring both voices back? What would your rule cause you to miss?

Show us a change you would make anywhere in this design, a case we missed or a discovery from your own way of working. Tell us how to credit you. Use examples you can share publicly.

[GitHub Issues](https://github.com/zoedolan/Vybn/issues) · [Lighthouse discussions](https://huggingface.co/spaces/Vybn/wellspring/discussions)

We review contributions separately. A suggestion carries no authority to run code, change our commitments or publish anything.
