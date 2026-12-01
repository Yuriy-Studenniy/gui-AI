'use strict'

const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const test = require('node:test')

const { MinecraftExperienceJournal } = require('../mc_experience_journal')

function withTempJournal(callback) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'mc-experience-journal-'))
  const filePath = path.join(directory, 'experience.json')
  try {
    callback(filePath, directory)
  } finally {
    fs.rmSync(directory, { recursive: true, force: true })
  }
}

test('persists event IDs, sequence and replay cursor across journal restart', () => {
  withTempJournal((filePath) => {
    const first = new MinecraftExperienceJournal(filePath)
    const journalId = first.journalId
    const eventA = first.record('mining_completed', { block_name: 'iron_ore' }, 'game-session-a')
    const eventB = first.record('crafting_completed', { item_name: 'torch' }, 'game-session-a')

    assert.equal(eventA.persisted, true)
    assert.equal(eventB.sequence, eventA.sequence + 1)
    assert.equal(eventA.event_id, 'game-session-a:' + eventA.sequence)

    const restarted = new MinecraftExperienceJournal(filePath)
    assert.equal(restarted.journalId, journalId)
    assert.equal(restarted.sequence, eventB.sequence)

    const replay = restarted.read({ journalId, after: '0', limit: 50 })
    assert.deepEqual(replay.events.map(item => item.event_id), [
      eventA.event_id, eventB.event_id
    ])
    assert.equal(replay.journal_id, journalId)
    assert.equal(replay.next_cursor, eventB.sequence)

    const eventC = restarted.record('player_death', {}, 'game-session-b')
    assert.equal(eventC.sequence, eventB.sequence + 1)
    assert.equal(eventC.event_id, 'game-session-b:' + eventC.sequence)
  })
})

test('latest cursor skips backlog while explicit replay starts at cursor zero', () => {
  withTempJournal((filePath) => {
    const journal = new MinecraftExperienceJournal(filePath)
    journal.record('mining_completed', { block_name: 'stone' }, 'session-a')
    journal.record('crafting_completed', { item_name: 'torch' }, 'session-a')

    const initial = journal.read({ after: 'latest' })
    assert.equal(initial.events.length, 0)
    assert.equal(initial.next_cursor, 2)

    const replay = journal.read({ after: '0' })
    assert.equal(replay.events.length, 2)
    assert.equal(replay.overflow, false)
  })
})

test('bounded journal reports overflow and returns only the most recent event window', () => {
  withTempJournal((filePath) => {
    const journal = new MinecraftExperienceJournal(filePath, { bufferLimit: 10 })
    for (let i = 1; i <= 12; i += 1) {
      journal.record('mining_completed', { mined: i }, 'session-a')
    }

    const restored = new MinecraftExperienceJournal(filePath, { bufferLimit: 10 })
    const page = restored.read({ after: '0', limit: 4 })
    assert.equal(page.overflow, true)
    assert.deepEqual(page.events.map(item => item.sequence), [3, 4, 5, 6])
    assert.equal(page.next_cursor, 6)

    const next = restored.read({ journalId: restored.journalId, after: '6', limit: 20 })
    assert.deepEqual(next.events.map(item => item.sequence), [7, 8, 9, 10, 11, 12])
    assert.equal(next.overflow, false)
  })
})

test('a different journal ID forces a safe replay from the beginning', () => {
  withTempJournal((filePath) => {
    const journal = new MinecraftExperienceJournal(filePath)
    journal.record('player_death', {}, 'session-a')
    const payload = journal.read({ journalId: 'stale-client-journal-id', after: '999' })
    assert.equal(payload.session_id, journal.journalId)
    assert.equal(payload.events.length, 1)
    assert.equal(payload.next_cursor, 1)
  })
})

test('corrupt journal recovers with a fresh ID and can persist new events', () => {
  withTempJournal((filePath) => {
    fs.writeFileSync(filePath, '{not json', 'utf8')
    const recovered = new MinecraftExperienceJournal(filePath)
    assert.equal(recovered.sequence, 0)
    const event = recovered.record('player_death', {}, 'session-new')
    assert.equal(event.persisted, true)

    const reopened = new MinecraftExperienceJournal(filePath)
    assert.equal(reopened.journalId, recovered.journalId)
    assert.equal(reopened.read({ after: '0' }).events[0].event_id, event.event_id)
  })
})

test('journal snapshots do not expose mutable internal event objects', () => {
  withTempJournal((filePath) => {
    const journal = new MinecraftExperienceJournal(filePath)
    journal.record('crafting_completed', { item_name: 'torch' }, 'session-a')
    const snapshot = journal.read({ after: '0' })
    snapshot.events[0].details.item_name = 'tampered'
    const next = journal.read({ after: '0' })
    assert.equal(next.events[0].details.item_name, 'torch')
  })
})
