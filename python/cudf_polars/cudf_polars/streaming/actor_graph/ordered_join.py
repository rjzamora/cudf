# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cursor-based equality joins for globally ordered inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pylibcudf as plc
from cudf_streaming.table_chunk import TableChunk, make_table_chunks_available_or_wait
from rapidsmpf.streaming.core.message import Message

from cudf_polars.dsl.ir import Join
from cudf_polars.streaming.actor_graph.collectives.allgather import AllGatherManager
from cudf_polars.streaming.actor_graph.collectives.ordering import split_key_run
from cudf_polars.streaming.actor_graph.collectives.slice_exchange import (
    SliceRoute,
    SparseExchange,
)
from cudf_polars.streaming.actor_graph.tracing import send_chunk
from cudf_polars.streaming.actor_graph.utils import (
    ChunkStore,
    concat_batch,
    empty_table_chunk,
    evaluate_join_pair,
    gather_in_task_group,
    recv_metadata,
    run_with_reservation,
    search_bound_positions,
    send_metadata,
)
from cudf_polars.utils.cuda_stream import stream_ordered_after
from cudf_polars.utils.dtypes import make_empty_column

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from cudf_streaming.channel_metadata import ChannelMetadata, OrderKey
    from cudf_streaming.table_chunk import AvailableTableChunk
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context

    from cudf_polars.dsl.ir import IRExecutionContext
    from cudf_polars.streaming.actor_graph.tracing import ActorTracer


class OrderedJoin:
    """
    Join ordered rows without requiring flat partition boundaries.

    The owner side stays on its original ranks. Each rank contributes its
    first owner key, and the next nonempty rank's start gives an inclusive
    upper routing bound. Opposite-side rows at a shared boundary go to both
    ranks. After the sparse exchange, a local cursor joins complete prefix
    windows once using the full equality keys.

    Rank starts give conservative intervals, so some nonmatching rows may be
    routed. Discovering exact rank ends would require buffering the owner
    input before the exchange.
    """

    def __init__(
        self,
        context: Context,
        comm: Communicator,
        ir: Join,
        ir_context: IRExecutionContext,
        ch_out: Channel[TableChunk],
        ch_left: Channel[TableChunk],
        ch_right: Channel[TableChunk],
        output_metadata: ChannelMetadata,
        owner_index: Literal[0, 1],
        owner_keys: tuple[OrderKey, ...],
        other_keys: tuple[OrderKey, ...],
        collective_id: int,
        tracer: ActorTracer | None,
    ) -> None:
        self.context = context
        self.comm = comm
        self.ir_context = ir_context
        self.ch_out = ch_out
        self.output_metadata = output_metadata
        self.owner_index = owner_index
        self.owner_keys = owner_keys
        self.other_keys = other_keys
        self.collective_id = collective_id
        self.tracer = tracer
        self.owner_ir, self.other_ir = (
            (ir.children[0], ir.children[1])
            if owner_index == 0
            else (ir.children[1], ir.children[0])
        )
        self.ch_owner, self.ch_other = (
            (ch_left, ch_right) if owner_index == 0 else (ch_right, ch_left)
        )
        maintain_order = (
            ("left" if owner_index == 0 else "right")
            if ir.options[0] in ("Inner", "Left", "Right")
            else "none"
        )
        # Outer and inner joins must preserve owner order for RowOrdering metadata.
        self.eval_ir = Join(
            ir.schema,
            ir.left_on,
            ir.right_on,
            (*ir.options[:5], maintain_order),
            ir.predicate,
            *ir.children[:2],
        )
        self._other: Iterator[Message] | None = None
        self._pending_other: tuple[TableChunk, int] | None = None
        self._sequence_number = 0

    def _key_table(
        self, chunk: AvailableTableChunk, keys: tuple[OrderKey, ...]
    ) -> plc.Table:
        """View the ordered key columns of a chunk."""
        columns = chunk.table_view().columns()
        return plc.Table([columns[key.column_index] for key in keys])

    def _first_key(self, chunk: AvailableTableChunk) -> TableChunk:
        """Copy the first retained key without holding the full chunk live."""
        table = plc.copying.slice(
            self._key_table(chunk, self.owner_keys), [0, 1], stream=chunk.stream
        )[0].copy(stream=chunk.stream)
        return TableChunk.from_pylibcudf_table(
            table, chunk.stream, exclusive_view=True, br=self.context.br()
        )

    def _empty_first_key(self) -> TableChunk:
        """Provide a typed empty key for a rank without retained rows."""
        stream = self.ir_context.get_cuda_stream()
        names = tuple(self.owner_ir.schema)
        table = plc.Table(
            [
                make_empty_column(self.owner_ir.schema[names[key.column_index]], stream)
                for key in self.owner_keys
            ]
        )
        return TableChunk.from_pylibcudf_table(
            table, stream, exclusive_view=False, br=self.context.br()
        )

    async def _gather_starts(
        self, owner_prefix: ChunkStore
    ) -> tuple[tuple[int, ...], AvailableTableChunk | None]:
        """Gather one retained-side start key from every rank."""
        first = None
        while (message := await self.ch_owner.recv(self.context)) is not None:
            chunk = TableChunk.from_message(message, br=self.context.br())
            if chunk.shape[0]:
                chunk, _ = await make_table_chunks_available_or_wait(
                    self.context, chunk, reserve_extra=0, net_memory_delta=0
                )
                first = await run_with_reservation(
                    self.context,
                    self.ir_context,
                    max(1, chunk.data_alloc_size() // chunk.shape[0]),
                    self._first_key,
                    chunk,
                )
            owner_prefix.insert(Message(message.sequence_number, chunk))
            if first is not None:
                break
        if first is None:
            first = await run_with_reservation(
                self.context, self.ir_context, 1, self._empty_first_key
            )
        async with AllGatherManager(
            self.context, self.comm, self.collective_id
        ) as gather:
            with gather.inserting() as inserter:
                await inserter.insert(0, first)
            gathered = await gather.extract_chunks(ordered=True)
        if len(gathered) != self.comm.nranks:
            raise RuntimeError("An ordered join rank did not provide a start key")
        ranks = tuple(rank for rank, chunk in enumerate(gathered) if chunk.shape[0])
        if not ranks:
            return ranks, None
        names = tuple(self.owner_ir.schema)
        starts = await concat_batch(
            [gathered[rank] for rank in ranks],
            self.context,
            {
                f"key_{i}": self.owner_ir.schema[names[key.column_index]]
                for i, key in enumerate(self.owner_keys)
            },
            self.ir_context,
        )
        return ranks, starts

    def _positions(
        self, chunk: AvailableTableChunk, starts: AvailableTableChunk
    ) -> tuple[list[int], list[int]]:
        """Find the inclusive rank intervals for one opposite-side chunk."""
        with stream_ordered_after(
            self.ir_context.get_cuda_stream,
            upstreams=(chunk.stream, starts.stream),
        ) as stream:
            return search_bound_positions(
                self._key_table(chunk, self.other_keys),
                starts.table_view(),
                [key.order for key in self.other_keys],
                [key.null_order for key in self.other_keys],
                stream,
            )

    def _copy_slice(
        self, chunk: AvailableTableChunk, start: int, stop: int
    ) -> TableChunk:
        """Make an independently owned local slice for spillable storage."""
        table = plc.copying.slice(
            chunk.table_view(), [start, stop], stream=chunk.stream
        )[0].copy(stream=chunk.stream)
        return TableChunk.from_pylibcudf_table(
            table, chunk.stream, exclusive_view=True, br=self.context.br()
        )

    async def _route_other(
        self,
        ranks: tuple[int, ...],
        starts: AvailableTableChunk | None,
        other: ChunkStore,
    ) -> None:
        """Route opposite-side slices and store arrivals in source-rank order."""
        sources = (
            tuple(rank for rank in range(self.comm.nranks) if rank != self.comm.rank)
            if self.comm.rank in ranks
            else ()
        )
        destinations = tuple(rank for rank in ranks if rank != self.comm.rank)
        with ChunkStore(self.context) as local:
            async with SparseExchange(
                self.context,
                self.comm,
                self.collective_id,
                sources=sources,
                destinations=destinations,
            ) as exchange:
                while (message := await self.ch_other.recv(self.context)) is not None:
                    if starts is None:
                        continue
                    chunk, _ = await make_table_chunks_available_or_wait(
                        self.context,
                        TableChunk.from_message(message, br=self.context.br()),
                        reserve_extra=0,
                        net_memory_delta=0,
                    )
                    if not chunk.shape[0]:
                        continue
                    lower, upper = await run_with_reservation(
                        self.context,
                        self.ir_context,
                        8 * len(ranks),
                        self._positions,
                        chunk,
                        starts,
                    )
                    routes = []
                    local_slice = None
                    for i, rank in enumerate(ranks):
                        start = lower[i]
                        stop = upper[i + 1] if i + 1 < len(ranks) else chunk.shape[0]
                        if start >= stop:
                            continue
                        if rank == self.comm.rank:
                            local_slice = (start, stop)
                        else:
                            routes.append(SliceRoute(rank, start, stop))
                    await exchange.insert_slices(chunk, routes)
                    if local_slice is not None:
                        start, stop = local_slice
                        local_chunk = (
                            chunk
                            if start == 0 and stop == chunk.shape[0]
                            else await run_with_reservation(
                                self.context,
                                self.ir_context,
                                chunk.data_alloc_size(),
                                self._copy_slice,
                                chunk,
                                start,
                                stop,
                            )
                        )
                        local.insert(Message(message.sequence_number, local_chunk))
                await exchange.finish()
                for rank in range(self.comm.nranks):
                    if rank == self.comm.rank:
                        chunks = local
                    elif rank in sources:
                        chunks = exchange.extract(rank)
                    else:
                        continue
                    with chunks:
                        for message in chunks:
                            other.insert(message)

    def _endpoints(self, chunk: AvailableTableChunk) -> plc.Table:
        """Copy the first and last retained keys of a complete batch."""
        keys = self._key_table(chunk, self.owner_keys)
        first = plc.copying.slice(keys, [0, 1], stream=chunk.stream)[0]
        last = plc.copying.slice(
            keys, [chunk.shape[0] - 1, chunk.shape[0]], stream=chunk.stream
        )[0]
        return plc.concatenate.concatenate([first, last], stream=chunk.stream)

    def _window_positions(
        self, chunk: AvailableTableChunk, endpoints: AvailableTableChunk
    ) -> tuple[int, int]:
        """Find opposite rows from the first through the last retained key."""
        with stream_ordered_after(
            self.ir_context.get_cuda_stream,
            upstreams=(chunk.stream, endpoints.stream),
        ) as stream:
            lower, upper = search_bound_positions(
                self._key_table(chunk, self.other_keys),
                endpoints.table_view(),
                [key.order for key in self.other_keys],
                [key.null_order for key in self.other_keys],
                stream,
            )
        return lower[0], upper[1]

    async def _join_complete(self, owner: TableChunk) -> None:
        """Join one completed retained-key range against its full window."""
        assert self._other is not None
        owner, _ = await make_table_chunks_available_or_wait(
            self.context, owner, reserve_extra=0, net_memory_delta=0
        )
        endpoint_table = await run_with_reservation(
            self.context,
            self.ir_context,
            max(1, owner.data_alloc_size() // owner.shape[0]) * 2,
            self._endpoints,
            owner,
        )
        endpoints = TableChunk.from_pylibcudf_table(
            endpoint_table, owner.stream, exclusive_view=True, br=self.context.br()
        )
        with ChunkStore(self.context) as window:
            while True:
                pending = self._pending_other
                if pending is None:
                    message = next(self._other, None)
                    if message is None:
                        break
                    chunk = TableChunk.from_message(message, br=self.context.br())
                    offset = 0
                else:
                    chunk, offset = pending
                self._pending_other = None
                chunk, _ = await make_table_chunks_available_or_wait(
                    self.context, chunk, reserve_extra=0, net_memory_delta=0
                )
                nrows = chunk.shape[0]
                if not nrows:
                    continue
                start, stop = await run_with_reservation(
                    self.context,
                    self.ir_context,
                    16,
                    self._window_positions,
                    chunk,
                    endpoints,
                )
                start = max(start, offset)
                if start == nrows:
                    continue
                if start < stop:
                    piece = (
                        chunk
                        if start == 0 and stop == nrows
                        else await run_with_reservation(
                            self.context,
                            self.ir_context,
                            chunk.data_alloc_size(),
                            self._copy_slice,
                            chunk,
                            start,
                            stop,
                        )
                    )
                    window.insert(Message(0, piece))
                if stop < nrows:
                    self._pending_other = (chunk, stop)
                    break
            if len(window):
                candidate = await concat_batch(
                    [
                        TableChunk.from_message(msg, br=self.context.br())
                        for msg in window
                    ],
                    self.context,
                    self.other_ir.schema,
                    self.ir_context,
                )
            else:
                candidate = await run_with_reservation(
                    self.context,
                    self.ir_context,
                    1,
                    empty_table_chunk,
                    self.other_ir,
                    self.context,
                    self.ir_context.get_cuda_stream(),
                )
        left, right = (
            (owner, candidate) if self.owner_index == 0 else (candidate, owner)
        )
        result = await evaluate_join_pair(
            self.context, self.eval_ir, self.ir_context, left, right
        )
        if result.shape[0]:
            await send_chunk(
                self.context,
                self.ch_out,
                result,
                self._sequence_number,
                tracer=self.tracer,
            )
            self._sequence_number += 1

    async def _join_local(self, owner_prefix: ChunkStore, other: ChunkStore) -> None:
        """Carry trailing equal-key rows and join completed retained ranges."""
        self._other = iter(other)
        carry = None

        async def chunks() -> AsyncIterator[Message]:
            for message in owner_prefix:
                yield message
            while (message := await self.ch_owner.recv(self.context)) is not None:
                yield message

        async for message in chunks():
            current = TableChunk.from_message(message, br=self.context.br())
            if not current.shape[0]:
                continue
            if carry is not None:
                first, rest = await split_key_run(
                    self.context,
                    self.ir_context,
                    current,
                    self.owner_keys,
                    leading=True,
                )
                assert first is not None
                head = await concat_batch(
                    [carry, first], self.context, self.owner_ir.schema, self.ir_context
                )
                carry = None
                if rest is not None:
                    await self._join_complete(head)
                    current = rest
                else:
                    current = head
            complete, carry = await split_key_run(
                self.context,
                self.ir_context,
                current,
                self.owner_keys,
                leading=False,
            )
            if complete is not None:
                await self._join_complete(complete)
        if carry is not None:
            await self._join_complete(carry)

    async def run(self) -> None:
        """Gather starts, route opposite rows, and stream local join results."""
        await gather_in_task_group(
            recv_metadata(self.ch_owner, self.context),
            recv_metadata(self.ch_other, self.context),
        )
        with (
            ChunkStore(self.context) as owner_prefix,
            ChunkStore(self.context) as other,
        ):
            ranks, starts = await self._gather_starts(owner_prefix)
            await self._route_other(ranks, starts, other)
            await send_metadata(self.ch_out, self.context, self.output_metadata)
            await self._join_local(owner_prefix, other)
        await self.ch_out.drain(self.context)
